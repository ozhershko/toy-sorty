#pragma once
#include <atomic>
#include <esp_timer.h>

// One-shot stop that does not depend on loop(). The callback runs in the esp_timer task, so the
// drive stop it calls must be short and safe to call from another task. It complements a physical
// power cutoff and does not replace one.
class Deadman {
  esp_timer_handle_t timer = nullptr;
  std::atomic<bool> fired{false};
  void (*halt)(void *) = nullptr;
  void *context = nullptr;
  static void expire(void *self) {
    Deadman *d=static_cast<Deadman *>(self);
    d->fired=true;
    d->halt(d->context);
  }

public:
  bool begin(void (*stop)(void *),void *owner) {
    halt=stop;
    context=owner;
    esp_timer_create_args_t args={};
    args.callback=&Deadman::expire;
    args.arg=this;
    args.name="deadman";
    return esp_timer_create(&args,&timer)==ESP_OK;
  }
  // False means there is no independent stop, so the caller must not energize anything.
  bool arm(uint32_t ms) {
    if(!timer) return false;
    esp_timer_stop(timer);
    fired=false;
    return esp_timer_start_once(timer,(uint64_t)ms*1000)==ESP_OK;
  }
  void cancel() {
    if(timer) esp_timer_stop(timer);
    fired=false;
  }
  bool tripped() const { return fired; }
};
