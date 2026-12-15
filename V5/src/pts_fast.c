/* Optional 64-bit Windows fast path for the scanner's ASCII XYZ.iii + integer.
   Rebuild from an x64 Native Tools Command Prompt, in a scratch directory:
   cl /nologo /O2 /MT /LD /fp:precise PATH\TO\pts_fast.c /Fe:pts_fast_x64.dll
   Copy only the DLL next to point_cache.py. No user compiler is necessary.
   Any token outside this restricted grammar falls back to the full parser.
*/
#include <stdint.h>
#include <stddef.h>

static int digit(unsigned char x) { return x >= '0' && x <= '9'; }
static int space(unsigned char x) { return x == ' ' || x == '\t'; }

__declspec(dllexport) int parse_xyz3(const unsigned char *p, size_t size,
                                    double *out, size_t rows) {
    const unsigned char *end = p + size;
    for (size_t i=0; i<rows; i++) {
        for (int c=0; c<4; c++) {
            while(p<end && space(*p)) p++;
            int neg = p<end && *p=='-';
            if(p<end && (*p=='+' || *p=='-')) p++;
            if(p==end || !digit(*p)) return 0;
            uint64_t v = 0;
            do {
                if(v>2147483648ULL) return 0;
                v = v*10 + (*p++-'0');
            } while(p<end && digit(*p));
            if(c<3) {
                if(end-p<4 || *p++!='.' || !digit(p[0]) || !digit(p[1]) || !digit(p[2])) return 0;
                v=v*1000+(p[0]-'0')*100+(p[1]-'0')*10+(p[2]-'0');
                p+=3;
                if(p==end || !space(*p)) return 0;
                out[4*i+c] = (neg ? -(double)v : (double)v)/1000.0;
            } else {
                if(v > (neg ? 2147483648ULL : 2147483647ULL)) return 0;
                out[4*i+c]=neg ? -(double)v : (double)v;
            }
        }
        while(p<end && space(*p)) p++;
        if(p<end && *p=='\r') p++;
        if(p<end && *p++!='\n') return 0;
    }
    return p==end;
}
