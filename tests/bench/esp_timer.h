#pragma once
#include <cstdint>

// Host stand-in. fireTimer() plays the esp_timer task while loop() is blocked.
using esp_err_t = int;
constexpr esp_err_t ESP_OK = 0;
struct esp_timer_create_args_t { void (*callback)(void *); void *arg; const char *name; };
struct HostTimer { esp_timer_create_args_t args; bool running; uint64_t us; };
using esp_timer_handle_t = HostTimer *;
inline HostTimer *lastTimer = nullptr;
inline esp_err_t esp_timer_create(const esp_timer_create_args_t *args,esp_timer_handle_t *out) {
  *out=lastTimer=new HostTimer{*args,false,0};
  return ESP_OK;
}
inline esp_err_t esp_timer_start_once(esp_timer_handle_t t,uint64_t us) {
  t->running=true;
  t->us=us;
  return ESP_OK;
}
inline esp_err_t esp_timer_stop(esp_timer_handle_t t) { t->running=false; return ESP_OK; }
inline void fireTimer() {
  if(lastTimer->running) {
    lastTimer->running=false;
    lastTimer->args.callback(lastTimer->args.arg);
  }
}
