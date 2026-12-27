/* Minimal startup code to run tests on an emulated Cortex-M microcontroller.
 * Files, printing and the exit code of the program are passed to the host with semihosting. */
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

extern uint32_t stack_top, bss_start, bss_end;
extern void initialise_monitor_handles(void);
int main(void);

void _init(void) {}
void _fini(void) {}

static void reset_handler(void)
{
#if defined(__ARM_FP)
	/* Enable the FPU: full access to coprocessors 10 and 11 */
	*(volatile uint32_t*)0xE000ED88 |= 0xFu << 20;
	__asm volatile("dsb\n\tisb");
#endif
	for (uint32_t* p = &bss_start; p < &bss_end; p++)
		*p = 0;
	initialise_monitor_handles();
	exit(main());
}

static void fault_handler(void)
{
	_exit(2);
}

__attribute__((section(".vectors"), used)) static void (*const vectors[])(void) = {
    (void (*)(void)) & stack_top, reset_handler, fault_handler, fault_handler,
    fault_handler, fault_handler, fault_handler};
