// Numbers by chance, for the C side of trials.
static uint64_t g_r;
static uint32_t rnd(void) { g_r = g_r * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(g_r >> 33); }
static int below(int64_t n) { return (int)(((uint64_t)rnd() << 31 | rnd()) % (uint64_t)n); }
static void seed(uint64_t s) { g_r = s * 2654435761u + 12345; for (int i = 0; i < 20; i++) rnd(); }
