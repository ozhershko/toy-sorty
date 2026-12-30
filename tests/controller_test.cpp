#include "../firmware/toy_sorty/controller.h"
#undef NDEBUG
#include <cassert>
#include <string>

struct Fake {
  bool safeFlag=true, armFlag=true, moving=false, trip=false;
  int servos[5]={900,900,900,900,900};
  int starts=0;
  std::string last;
  void stop(){ moving=false; }
  bool safe(){return safeFlag;}
  int rangeMm(){return 550;}
  bool start(const char *,uint32_t) {++starts; moving=true; return true;}
  bool armSafe(){return armFlag;}
  bool tripped(){return trip;}
  int servo(int i){return servos[i];}
  bool moveServos(const uint16_t *t,uint32_t) {for(int i=0;i<5;++i) servos[i]=t[i]; return true;}
  void reply(uint32_t id,const char *kind,const char *value) {
    last=std::to_string(id)+" "+kind+" "+value;
  }
  void status(uint32_t,bool,bool,int mm){assert(mm==550);}
};

int main() {
  Fake f;
  Controller<Fake> c(f);
  c.boot();
  auto send=[&](std::string s,uint32_t t=0){for(char x:s+"\n") c.feed(x,t);};
  send("TS2 1 FWD 80");
  assert(!f.moving && f.last=="1 ERR LOCKED");
  send("TS2 2 HELLO 0");
  send("TS2 3 ARM 0");
  send("TS2 4 LEFT 80");
  assert(f.moving && f.last=="4 ACK OK");
  c.tick(79);assert(f.moving);
  c.tick(80);assert(!f.moving && f.last=="4 DONE OK");
  send("TS2 4 LEFT 80",90);assert(f.starts==1 && f.last=="4 ERR DUP,4");
  send("TS2 5 HELLO 0");
  send("TS2 6 ARM 0");
  send("TS2 7 RIGHT 120",250);
  c.tick(300);assert(!f.moving && f.last=="7 ERR WATCHDOG");
  send("TS2 8 ARM 0");assert(f.last=="8 ERR LOCKED");
  send("TS2 9 HELLO 0");send("TS2 10 ARM 0");
  send("TS2 11 PING 0",240);send("TS2 12 FWD 100",350);
  assert(f.moving);
  send("TS2 13 STOP 0",351);assert(!f.moving);
  send("TS2 14 HELLO 0");send("TS2 15 ARM 0");send("TS2 16 BACK 90");
  f.safeFlag=false;c.tick(6);assert(!f.moving && f.last=="16 ERR SENSOR");
  send("TS2 17 FWD 121");assert(f.last=="17 ERR RANGE");
  for(auto bad:{"","TS2 1  ARM 0","TS2 2 FWD -1","TS2 4294967297 ARM 0","TS1 5 PING 0","TS2 5 ARM 0 junk"}) {
    send(bad);assert(f.last=="0 ERR FORMAT");
  }
  send(std::string(80,'A')+"TS2 18 ARM 0");assert(f.last=="0 ERR FORMAT");
  f.safeFlag=true;
  send("TS2 19 HELLO 0");send("TS2 20 ARM 0",0xfffffff0u);
  send("TS2 21 LEFT 20",0xfffffff1u);
  c.tick(6);assert(!f.moving && f.last=="21 DONE OK");
  send("TS2 22 STATUS 0",10);
  send("TS2 23 FWD 20",12);
  send("TS2 24 HELLO 0",13);assert(!f.moving);

  // Arm frames: staged as a set, bounded in range and rate, one motion at a time.
  auto stage=[&](int id,int value,uint32_t t){for(int i=0;i<5;++i)
    send("TS2 "+std::to_string(id+i)+" S"+std::to_string(i)+" "+std::to_string(value),t);};
  send("TS2 30 S0 900",20);assert(f.last=="30 ERR LOCKED");
  send("TS2 31 HELLO 0",20);send("TS2 32 ARM 0",20);
  send("TS2 33 MOVE 50",20);assert(f.last=="33 ERR STAGE");
  send("TS2 34 HELLO 0",20);send("TS2 35 ARM 0",20);
  stage(36,1000,20);assert(f.servos[0]==900 && f.last=="40 DONE OK");
  send("TS2 41 MOVE 50",20);assert(f.servos[0]==1000 && f.last=="41 ACK OK");
  send("TS2 42 S0 900",21);assert(f.last=="42 ERR LOCKED" && f.servos[0]==1000);
  send("TS2 43 HELLO 0",22);send("TS2 44 ARM 0",22);
  stage(45,1000,22);send("TS2 50 MOVE 60",22);
  c.tick(82);assert(f.last=="50 DONE OK");
  stage(51,1101,83);send("TS2 56 MOVE 50",83);assert(f.last=="56 ERR RATE" && f.servos[0]==1000);
  send("TS2 57 HELLO 0",84);send("TS2 58 ARM 0",84);
  f.servos[2]=-1;stage(59,1000,84);send("TS2 64 MOVE 50",84);assert(f.last=="64 ERR REF");
  f.servos[2]=1000;send("TS2 65 HELLO 0",85);send("TS2 66 ARM 0",85);
  send("TS2 67 S4 1801",85);assert(f.last=="67 ERR RANGE");
  send("TS2 68 HELLO 0",85);send("TS2 69 ARM 0",85);send("TS2 70 S5 10",85);
  assert(f.last=="70 ERR RANGE");
  send("TS2 71 HELLO 0",85);send("TS2 72 ARM 0",85);send("TS2 73 S5 0",85);
  assert(f.last=="73 ERR OP");
  send("TS2 74 HELLO 0",85);send("TS2 75 ARM 0",85);stage(76,1000,85);
  f.armFlag=false;send("TS2 81 MOVE 50",85);assert(f.last=="81 ERR LOCKED");
  f.armFlag=true;
  // The independent timer had to stop the drive, so the pulse must not report success.
  send("TS2 82 HELLO 0",86);send("TS2 83 ARM 0",86);send("TS2 84 FWD 50",86);
  f.trip=true;c.tick(200);assert(!f.moving && f.last=="84 ERR TIMER");
  f.trip=false;
  // The rate limit applies in both directions.
  send("TS2 85 HELLO 0",200);send("TS2 86 ARM 0",200);
  stage(87,899,200);send("TS2 92 MOVE 50",200);assert(f.last=="92 ERR RATE" && f.servos[0]==1000);
  // The duplicate reply carries the last accepted ID at full width.
  send("TS2 2147483647 STOP 0",201);
  send("TS2 1 HELLO 0",201);assert(f.last=="1 ERR DUP,2147483647");
}
