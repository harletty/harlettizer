/* Test driver only. Build against a local libopus source tree as described
   in docs/opus.md. No implementation from this file ships in the CLI. */
#include <stdint.h>
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error Expected a little-endian host for the test driver
#endif
_Static_assert(sizeof(int) == 4 && sizeof(float) == 4, "expected 32-bit test words");
#include <stdio.h>
#include <stdlib.h>
#include "modes.h"
#include "celt.h"
#include "bands.h"
#include "entenc.h"
#include "laplace.h"
#include "vq.h"
#include "cwrs.h"

static void write_bytes(const void *p, size_t n) {
    if (fwrite(p, 1, n, stdout) != n) exit(1);
}

static uint32_t random_word(uint32_t *s) {
    return *s = *s * 1664525u + 1013904223u;
}

static void transforms(void) {
    const CELTMode *m = opus_custom_mode_create(48000, 960, NULL);
    if (!m) exit(1);
    uint32_t seed = 41;
    float memory = 0;
    for (int lm = 0; lm <= 3; lm++) {
        int n = 120 << lm;
        for (int test = 0; test < 32; test++) {
            float pcm[2160], x[1080], freq[960], amp[21], unit[960] = {0};
            int stride = test % 2 ? 1 << lm : 1;
            for (int i = 0; i < 2*(n+120); i++)
                pcm[i] = ((int)(random_word(&seed) >> 8) - 8388608) / 8388608.f;
            celt_preemphasis(pcm+(test%2), x, n+120, 2, 1, m->preemph, &memory, 0);
            write_bytes(x, (n+120)*sizeof(float));
            for (int j = 0; j < stride; j++)
                clt_mdct_forward_c(&m->mdct, x+120*j, freq+j, m->window,
                                   120, stride == 1 ? 3-lm : 3, stride, 0);
            compute_band_energies(m, freq, amp, 21, 1, lm, 0);
            normalise_bands(m, freq, unit, amp, 21, 1, 1 << lm);
            write_bytes(freq, n*sizeof(float));
            write_bytes(amp, sizeof(amp));
            write_bytes(unit, n*sizeof(float));
        }
    }
}

static void entropy(void) {
    const unsigned char cdf[] = {193, 109, 55, 0};
    const opus_uint16 wide[] = {30001, 1131, 1000, 0};
    uint32_t seed = 17;
    for (int test = 0; test < 256; test++) {
        unsigned char payload[512];
        ec_enc e;
        ec_enc_init(&e, payload, sizeof(payload));
        ec_enc_uint(&e, 0, 8);
        for (int i = 0; i < 96; i++) {
            uint32_t v = random_word(&seed);
            if (i == test%96) ec_enc_patch_initial_bits(&e, test%8, 3);
            switch (i%7) {
            case 0: ec_enc_bit_logp(&e, v>>31, 1+v%15); break;
            case 1: ec_enc_icdf(&e, v%4, cdf, 8); break;
            case 2: ec_enc_icdf16(&e, v%4, wide, 15); break;
            case 3: ec_enc_uint(&e, v%(v|257u), v|257u); break;
            case 4: ec_enc_bits(&e, v&((1u<<(1+v%25))-1), 1+v%25); break;
            case 5: {
                int delta = (int)(v%129)-64;
                ec_laplace_encode(&e, &delta, 8000+v%12000, 1000+v%10000);
                write_bytes(&delta, sizeof(delta));
                break;
            }
            case 6: ec_encode(&e, v%17, v%17+2, 19); break;
            }
            uint32_t state[] = {e.rng, ec_tell(&e), ec_tell_frac(&e)};
            write_bytes(state, sizeof(state));
        }
        unsigned len = (ec_tell(&e)+7)/8;
        ec_enc_shrink(&e, len);
        ec_enc_done(&e);
        if (ec_get_error(&e)) exit(2);
        write_bytes(&len, sizeof(len));
        write_bytes(payload, len);
    }
}

static void pulses(void) {
    const int sizes[][2] = {{2,128},{4,64},{8,12},{16,6},{32,5},{176,3}};
    uint32_t seed = 59;
    for (int test = 0; test < 384; test++) {
        int n = sizes[test%6][0], k = sizes[test%6][1];
        float x[176];
        int y[176];
        for (int j = 0; j < n; j++) {
            float v = ((int)(random_word(&seed) >> 8) - 8388608) / 134217728.f;
            x[j] = test < 6 ? 0.f : test < 12 ? 0.125f : v;
        }
        float yy = op_pvq_search_c(x, y, k, n, 0);
        write_bytes(&yy, sizeof(yy));
        write_bytes(y, n*sizeof(int));
        ec_enc e;
        unsigned char payload[5];
        ec_enc_init(&e, payload, sizeof(payload));
        encode_pulses(y, n, k, &e);
        ec_enc_done(&e);
        if (ec_get_error(&e)) exit(3);
        write_bytes(payload, sizeof(payload));
    }
}

int main(void) {
    transforms();
    entropy();
    pulses();
    return fflush(stdout) == 0 ? 0 : 1;
}
