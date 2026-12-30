// The real controller on stdin and stdout. "open" imitates a commissioned board, "locked" the sketch.
#include "../firmware/toy_sorty/controller.h"
#include <chrono>
#include <cstdio>
#include <poll.h>
#include <unistd.h>

struct Host {
  bool open;
  int servos[5]={900,900,900,900,900};
  void stop() {}
  bool safe() { return open; }
  bool armSafe() { return open; }
  bool tripped() { return false; }
  bool start(const char *,uint32_t) { return true; }
  int servo(int i) { return servos[i]; }
  bool moveServos(const uint16_t *target,uint32_t) {
    for(int i=0;i<5;++i) servos[i]=target[i];
    return true;
  }
  int rangeMm() { return -1; }
  void reply(uint32_t id,const char *kind,const char *detail) {
    if(!open && !strcmp(kind,"DONE")) detail="BENCH";
    std::printf("TS2 %lu %s %s\n",(unsigned long)id,kind,detail);
    std::fflush(stdout);
  }
  void status(uint32_t id,bool enabled,bool busy,int mm) {
    std::printf("TS2 %lu DONE %d,%d,%d\n",(unsigned long)id,enabled,busy,mm);
    std::fflush(stdout);
  }
};

int main(int count,char **words) {
  using namespace std::chrono;
  const auto begin=steady_clock::now();
  auto now=[&] {
    return (uint32_t)duration_cast<milliseconds>(steady_clock::now()-begin).count();
  };
  Host host{count>1 && !strcmp(words[1],"open")};
  Controller<Host> controller(host);
  controller.boot();
  for(;;) {
    controller.tick(now());
    pollfd input{0,POLLIN,0};
    if(poll(&input,1,1)>0) {
      char ch;
      if(read(0,&ch,1)!=1) return 0;
      controller.feed(ch,now());
    }
  }
}
