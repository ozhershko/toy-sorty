#include "../firmware/toy_sorty/toy_sorty.ino"
#undef NDEBUG
#include <cassert>

int main() {
  setup();
  loop();
  assert(!board.safe() && !board.armSafe() && !board.start("FWD",50) && board.rangeMm()==-1);
  const uint16_t target[5]={};
  assert(board.servo(0)==-1 && !board.moveServos(target,100));
  const char *request="TS2 1 HELLO 0\nTS2 2 ARM 0\nTS2 3 FWD 50\nTS2 4 MOVE 50\nTS2 4 STOP 0\n";
  while (*request) controller.feed(*request++,millis());
  assert(Serial.out==
         "TS2 1 ACK OK\nTS2 1 DONE BENCH\nTS2 2 ERR LOCKED\nTS2 3 ERR LOCKED\n"
         "TS2 4 ERR LOCKED\nTS2 4 ERR DUP,4\n");

  // The timer must stop the drive without any help from loop().
  static int halts=0;
  Deadman d;
  assert(!d.arm(50));  // No timer, no motion.
  assert(d.begin([](void *) { ++halts; },nullptr) && d.arm(70) && lastTimer->us==70000);
  fireTimer();
  assert(d.tripped() && halts==1);
  assert(d.arm(70) && !d.tripped());
  d.cancel();
  fireTimer();
  assert(!d.tripped() && halts==1);
}
