#include <Arduino.h>
#include "controller.h"
#include "deadman.h"
#include "kit.h"

struct Board {
#ifdef TOY_SORTY_KIT
  Kit kit;
  void init() { kit.initStopped(); }
  void halt() { kit.stop(); }
#else
  // Serial bench target only, with motor driver physically disconnected.
  void init() {}
  void halt() {}
#endif
  Deadman deadman;
  void stop() {
    deadman.cancel();
    halt();
  }
  bool safe() { return false; }     // No validated obstacle or electrical interlock.
  bool armSafe() { return false; }  // No measured joint limits or verified power supply.
  bool tripped() { return deadman.tripped(); }
  bool start(const char *,uint32_t ms) {
    // Arm the timer first. Without it a blocked loop() could leave a motor running.
    if (!safe() || !deadman.arm(ms+20)) return false;
    deadman.cancel();
    return false;  // The drive binding is missing until the kit libraries are reviewed.
  }
  int servo(int) { return -1; }  // No surveyed reference position.
  bool moveServos(const uint16_t *,uint32_t) { return false; }
  int rangeMm() { return -1; }
  void reply(uint32_t id,const char *kind,const char *detail) {
#ifndef TOY_SORTY_KIT
    if (!strcmp(kind,"DONE")) detail="BENCH";
#endif
    Serial.printf("TS2 %lu %s %s\n",(unsigned long)id,kind,detail);
  }
  void status(uint32_t id,bool enabled,bool busy,int mm) {
    Serial.printf("TS2 %lu DONE %d,%d,%d\n",(unsigned long)id,enabled,busy,mm);
  }
};
Board board;
Controller<Board> controller(board);

void setup() {
  board.init();
  board.deadman.begin([](void *context) { static_cast<Board *>(context)->halt(); },&board);
  controller.boot();
  Serial.begin(115200);
  enableLoopWDT();  // Reset the board if loop() blocks for seconds. Boot starts stopped.
}

void loop() {
  controller.tick(millis());
  for(int i=0; i<32 && Serial.available()>0; ++i) {
    int ch=Serial.read();
    if(ch>=0) controller.feed((char)ch,millis());
  }
}
