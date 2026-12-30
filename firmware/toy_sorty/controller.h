#pragma once
#include <stdint.h>
#include <string.h>

// IO offers stop(), start(op, ms), safe(), armSafe(), servo(i), moveServos(target, ms), tripped(),
// rangeMm(), status(id, armed, busy, mm) and reply(id, kind, value).
// All must be bounded and nonblocking. No dynamic allocation in the receive path.
// stop() stops the drive and freezes the servo setpoints. It never releases a held object.
// start() must arm an independent timer that stops the drive if this loop is blocked.
// tripped() reports that this timer had to act. servo(i) returns the reference setpoint in tenths
// of a degree, or -1 while it is unknown.
template<class IO> class Controller {
  IO &io;
  char line[64];
  unsigned used = 0;
  bool discarding = false, ready = false, armed = false;
  enum { SERVOS = 5, MAX_DECIDEG = 1800, MAX_RATE = 2 };  // MAX_RATE: tenths of a degree per ms.
  uint16_t target[SERVOS] = {0, 0, 0, 0, 0};
  uint8_t staged = 0;
  uint32_t last = 0, active = 0, started = 0, beat = 0, duration = 0;

  static bool number(const char *s, uint32_t &v) {
    if (!*s || (*s=='0' && s[1])) return false;
    v=0;
    for (; *s; ++s) {
      if (*s<'0'||*s>'9') return false;
      uint32_t digit=*s-'0';
      if (v>(2147483647U-digit)/10U) return false;
      v=v*10+digit;
    }
    return true;
  }
  void latch() {
    io.stop();
    ready=armed=false;
    active=0;
    staged=0;
  }
  void duplicate(uint32_t id) {
    // Report the last accepted ID so a restarted host can continue above it.
    char detail[16]="DUP,", digits[10];
    unsigned n=0, at=4;
    uint32_t v=last;
    do digits[n++]=(char)('0'+v%10); while(v/=10);
    while(n) detail[at++]=digits[--n];
    detail[at]=0;
    fail(id,detail);
  }
  const char *moveError(uint32_t ms) {
    if(staged!=(1U<<SERVOS)-1) return "STAGE";
    for(int i=0;i<SERVOS;++i) {
      int now=io.servo(i);
      if(now<0) return "REF";
      int delta=(int)target[i]-now;
      if((uint32_t)(delta<0?-delta:delta)>ms*MAX_RATE) return "RATE";
    }
    return nullptr;
  }
  void fail(uint32_t id, const char *why) {
    latch();
    io.reply(id,"ERR",why);
  }
  void dispatch(uint32_t now) {
    char *fields[4]={line,nullptr,nullptr,nullptr};
    int n=1;
    for(char *s=line; *s; ++s) {
      if (*s==' ') {
        if(n==4) return fail(0,"FORMAT");
        *s=0;
        fields[n++]=s+1;
      }
    }
    uint32_t id=0, ms=0;
    if(n!=4 || strcmp(fields[0],"TS2") || !number(fields[1],id) || !id ||
       !number(fields[3],ms)) return fail(0,"FORMAT");
    const char *op=fields[2];
    if(id<=last) return duplicate(id);
    last=id;
    bool drive=!strcmp(op,"FWD") || !strcmp(op,"BACK") || !strcmp(op,"LEFT") || !strcmp(op,"RIGHT");
    bool servo=op[0]=='S' && op[1]>='0' && op[1]<'0'+SERVOS && !op[2], move=!strcmp(op,"MOVE");
    if(drive ? (!ms || ms>120) : servo ? ms>MAX_DECIDEG : move ? (ms<10 || ms>200) : ms!=0)
      return fail(id,"RANGE");
    if(!strcmp(op,"STOP")) latch();
    else if(!strcmp(op,"HELLO")) {latch(); ready=true;}
    else if(!strcmp(op,"STATUS")) {
      io.reply(id,"ACK","OK");
      io.status(id,armed,active!=0,io.rangeMm());
      return;
    } else if(!strcmp(op,"ARM")) {
      if(!ready || armed || !io.safe()) return fail(id,"LOCKED");
      armed=true;
      beat=now;
    } else if(!strcmp(op,"PING")) {
      if(!armed) return fail(id,"LOCKED");
      beat=now;
    } else if(drive) {
      if(!armed || active || !io.safe()) return fail(id,"LOCKED");
      io.reply(id,"ACK","OK");
      if(!io.start(op,ms)) return fail(id,"DRIVER");
      started=now;
      duration=ms;
      active=id;
      return;
    } else if(servo) {
      if(!armed || active || !io.armSafe()) return fail(id,"LOCKED");
      target[op[1]-'0']=(uint16_t)ms;
      staged|=(uint8_t)(1U<<(op[1]-'0'));
    } else if(move) {
      if(!armed || active || !io.safe() || !io.armSafe()) return fail(id,"LOCKED");
      if(const char *why=moveError(ms)) return fail(id,why);
      io.reply(id,"ACK","OK");
      if(!io.moveServos(target,ms)) return fail(id,"DRIVER");
      staged=0;
      started=now;
      duration=ms;
      active=id;
      return;
    } else return fail(id,"OP");
    io.reply(id,"ACK","OK");
    io.reply(id,"DONE","OK");
  }

public:
  explicit Controller(IO &adapter):io(adapter) {}
  void boot() { latch(); }
  void tick(uint32_t now) {
    if (armed && now-beat>=300) return fail(active,"WATCHDOG");
    if (armed && !io.safe()) return fail(active,"SENSOR");
    if (armed && io.tripped()) return fail(active,"TIMER");
    if (active && now-started>=duration) {
      io.stop();
      io.reply(active,"DONE","OK");
      active=0;
    }
  }
  void feed(char ch,uint32_t now) {
    tick(now);
    if(discarding) {
      if(ch=='\n') discarding=false;
      return;
    }
    if(ch=='\n') {
      line[used]=0;
      used=0;
      dispatch(now);
    } else if(ch<' ' || ch>'~' || used>=sizeof(line)-1) {
      used=0;
      discarding=true;
      fail(0,"FORMAT");
    } else line[used++]=ch;
  }
};
