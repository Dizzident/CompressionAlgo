// The C side of the trial of the tables of numbers: prints those of prototype/fast, as they are when it packs or restores. A line for each: the crate that has it, its name there, and the numbers;
// floats as their bits. See compare.py.
#define main fast_main
#include "fast.c"
#undef main
static uint32_t f32(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
static uint64_t f64(double v) { uint64_t u; memcpy(&u, &v, 8); return u; }
#define ROW(name, n, value) do { printf("%s", name); for (int i = 0; i < (n); i++) printf(" %lld", (long long)(value)); puts(""); } while (0)
int main(void) {
    bwtcm_tables(); reccm_tables(); px_tables(); lap_init(); dw_tables();
    pthread_once(&mx_once, mx_tables); pthread_once(&ln_once, ln_tables); pthread_once(&tk_once, tk_tables); df_tables();
    // the numbers that paths begin with, and how they are drawn as curves
    const char *const curves[] = {"lists", "recent", "samples", "few", "distance", "lapped"};
    char s[64];
    for (int k = 0; k < 6; k++) {
        sprintf(s, "%s SQUASH", curves[k]); ROW(s, 4096, SQUASH_T[i]);
        if (k < 4) { sprintf(s, "%s STRETCH", curves[k]); ROW(s, 4096, STRETCH[i]); }
        if (k < 3) { sprintf(s, "%s RECIP", curves[k]); ROW(s, 256, RECIP[i]); }
    }
    ROW("columns COST", 4096, RC_COST[i]);
    ROW("matches ODDS", MX_ODD, f32(MX_ODDS[i]));
    ROW("matches RARE", MX_RARES, MX_RARE[i]);
    ROW("pixels START", 32, f32(((const float *)PX.cut[0])[i]));
    ROW("pixels SLOPE", 32, f32(((const float *)PX.cut[1])[i]));
    ROW("pixels RATE", 32, f32(PX.rate[i / 16][i % 16]));
    // paths 4 and 14
    for (int k = 0; k < 3; k++) for (int j = 0; j < 8; j++) {
        sprintf(s, "%s %s%d", k ? "last" : "past", k == 0 ? "MIXED" : k == 1 ? "PROGRAM" : "CODED", j);
        ROW(s, 8192, MX_NEXT[k][(8192 * j + i) >> 8][i & 255]);
    }
    ROW("last BITS", 9 * 56 * 16, BORN_NW[i / 896][i / 16 % 56][i % 16]);
    ROW("last LAYER", 9 * 16 * 4, BORN_NV[i / 64][i / 4 % 16][i % 4]);
    ROW("last ASKED", 9 * 36 * 16, BORN_NA[i / 576][i / 16 % 36][i % 16]);
    ROW("last SHIFTS", 9 * 36 * 3, BORN_NB[i / 108][i / 3 % 36][i % 3]);
    ROW("last ALSO", 9 * 16, BORN_NA1[i / 16][i % 16]);
    ROW("last RUNS", 9 * 8 * 32 * 3, BORN_NR[i / 768][i / 96 % 8][i / 3 % 32][i % 3]);
    ROW("last TOLD", 9 * 64 * 3, BORN_NT[i / 192][i / 3 % 64][i % 3]);
    ROW("last HINTS", 9, BORN_NH[i][68]);
    ROW("contexts NEAR", 9 * 12, LN_A[i / 12][i % 12]);
    ROW("contexts AWAY", 9 * 12, LN_B[i / 12][i % 12]);
    op_tables();
    ROW("paired ODDS", OP_ODDS, OP_P[i]);
    ROW("past THIRD", 2 * 12, LN_MASK3[i / 12][i % 12]);
    ROW("past FOURTH", 2 * 12, LN_MASK4[i / 12][i % 12]);
    ROW("spelling RATE", 16, LN_RATE[i]);
    Ln *const fresh = ln_new(4096, 4096, LN_EVEN);
    ROW("leaps HOLDS", 20, fresh->hold[i * 24]);
    ln_free(fresh);
    ROW("spelling ODDS", 4096, (int16_t)((int32_t)(f32((float)i + 0.5f) - f32(4096.0f - ((float)i + 0.5f))) >> 13));        // ln_odds1, which C has only without its lanes
    ROW("digits TEN", 20, AR_TEN[i]);
    ROW("counters TEN", 18, NF_TEN[i]);
    ROW("around MASKS", BI_N * BI_ROWS, BI_MASK[i % BI_ROWS][i / BI_ROWS]);
    ROW("around STIRS", BI_ROWS, BI_MUL[i]);
    Bi *const b = bi_new(1);
    ROW("around RATES", BI_LIM + 1, b->rate[i]);
    static Res r;
    res_init(&r);
    ROW("gaps MIDDLES", 64, ({ int at = 64; for (int j = RES_CTX - 1; i && j >= 0; j--) if (r.len[j][i] == 40000) at = j; at; }));     // from which length on a 1 is likely there
    // the ranks of sorted data, tokens and words
    static DC d;
    dc_init(&d, 1);
    ROW("distance RANKS", DC_RN, d.rs[i] >> 16);
    ROW("distance RUNS", DC_LN, d.ls[i] >> 16);
    ROW("distance RANK_WEIGHTS", DC_RM * DC_NI, f32(d.rw[i / DC_NI * 16 * DC_NI + i % DC_NI]));
    ROW("distance RUN_WEIGHTS", DC_LM * DC_NI, f32(d.lw[i / DC_NI * 16 * DC_NI + i % DC_NI]));
    ROW("distance RATE", 32, f32(DC_RATE[i]));
    ROW("symbols WEIGHTS", 518 * 8, BORN_W[i / 8][i % 8]);
    ROW("symbols TRUST", 2 * 256 * 8, BORN_CONF[i / 2048][i / 8 % 256][i % 8]);
    ROW("symbols SQUASH", 4096, TK_SQ[i]);
    ROW("tokens RIGHT", 16 * 256, BORN_RIGHT[i / 256][i % 256]);
    ROW("tokens VOTES", 2 * 53 * 16, BORN_G[i / 848][i / 16 % 53][i % 16]);
    ROW("forecast TENS", 42, f64(TK_TEN[i]));
    ROW("forecast POWERS", 20, DC_TEN[i]);
    ROW("tables POWERS", 7, f64(POW10[i]));
    for (int k = 0; k < 2; k++) printf("words %s %s\n", k ? "TECHNICAL" : "PROSE", k ? WORDS_TECH : WORDS_PROSE);
    uint8_t usual[16];
    en_usual(usual);
    ROW("words USUAL", 16, usual[i]);
    // pictures and films
    static LapPredictor p;
    lap_predictor(&p);
    ROW("lapped FINE", 1024, p.fine[i]);
    ROW("lapped COARSE", 1024, p.coarse[i]);
    ROW("lapped SHORT_POSTS", LP_NX[0], LP_X[0][i]);
    ROW("lapped LONG_POSTS", LP_NX[1], LP_X[1][i]);
    ROW("scans ORDER", 64, CS_ORDER[i]);
    ROW("scans MANY", CS_KINDS, CS_ORDERS[i].n);
    ROW("scans COLORS", CS_KINDS, CS_ORDERS[i].colors);
    ROW("scans WIDE", CS_KINDS, CS_ORDERS[i].wide);
    ROW("scans HIGH", CS_KINDS, CS_ORDERS[i].high);
    ROW("squares ZONE", 64, CS_ZONE[i]);
    ROW("planes UP", 4 + GUPS, i < 4 ? 0 : GUP[i - 4][0]);
    ROW("planes RIGHT", 4 + GUPS, i < 4 ? 6 - i : GUP[i - 4][1] + 8);
    ROW("fax LONG", 2 * 91, FX_RUN[i / 91][i % 91].bits);
    ROW("fax CODE", 2 * 91, FX_RUN[i / 91][i % 91].code);
    ROW("fax FAR_LONG", 13, FX_LONG[i].bits);
    ROW("fax FAR_CODE", 13, FX_LONG[i].code);
    ROW("shapes HALF", VK_SHAPES * 33, VK_HALF[i / 33][i % 33]);
    ROW("strips CARE", V_CARES * 9, ((const uint8_t *)V_CARE)[i]);
    ROW("strips LANE", VK_LANES, VK_LANE[i]);
    ROW("strips ABOVE", V_NEAR, -VN[i][1]);
    ROW("strips BACK", V_NEAR, -VN[i][0] - 4 * VN[i][1]);
    ROW("strips COLUMN", V_NEAR, 64 + VN[i][0]);
    ROW("strips ROWS", V_BEFORE, 1 + VE[i][1]);
    ROW("strips COLUMNS", V_BEFORE, 1 + VE[i][0]);
    ROW("strips BESIDE_ROW", V_BESIDE, 2 + VB[i][1]);
    ROW("strips BESIDE_COLUMN", V_BESIDE, 2 + VB[i][0]);
    ROW("strips ROUND_ROW", V_ROUND, 2 + VR[i][1]);
    ROW("strips ROUND_COLUMN", V_ROUND, 2 + VR[i][0]);
    ROW("strips FILTER", 32, VF[i / 4][i % 4]);
    ROW("strips AROUND", V_THEN - 1, 1 + VT9[i + 1][0] + 4 * (1 + VT9[i + 1][1]));
    // packed streams
    ROW("prefix LENGTH", 29, DF_LEN[i]);
    ROW("prefix LENGTH_EXTRA", 29, DF_LENX[i]);
    ROW("prefix LENGTH_SLOT", 259, DF_LSLOT[i]);
    ROW("prefix DISTANCE", 30, DF_DIST[i]);
    ROW("prefix DISTANCE_EXTRA", 30, DF_DISTX[i]);
    ROW("prefix ORDER", 19, DF_ORDER[i]);
    return 0;
}
