/* V4 CPU point raster. Input arrays are validated by display.py.
   No memory ownership crosses the DLL boundary. Build for x64 without fast-math. */
#include <stdint.h>
#include <stddef.h>
#include <emmintrin.h>
#define ENTRY __declspec(dllexport)

typedef struct {
    double x0,x1,y0,y1,sx,sy;
    int32_t width,height;
} View;

static __forceinline int32_t pixel(const View *v, double a, double b){
    if (!(a >= v->x0 && a <= v->x1 && b >= v->y0 && b <= v->y1)) return -1;
    int x=_mm_cvtsd_si32(_mm_set_sd((a-v->x0)*v->sx));
    int y=_mm_cvtsd_si32(_mm_set_sd((v->y1-b)*v->sy));
    if ((unsigned)x >= (unsigned)v->width || (unsigned)y >= (unsigned)v->height) return -1;
    return y*v->width+x;
}

ENTRY void density(const View *v, size_t n, const double *x, const double *y,
                   const uint8_t *eligible, uint32_t *counts, int32_t *map){
    for (size_t i=0;i<n;++i){
        int p=(!eligible || eligible[i]) ? pixel(v,x[i],y[i]) : -1;
        if (map) map[i]=p;
        if (p>=0) counts[p]++;
    }
}

ENTRY int composite(const View *v, size_t n, const double *x, const double *y,
                    const uint8_t *eligible, const int32_t *map,
                    const uint8_t *labels, const uint8_t *selected,
                    const uint8_t *ranks, const uint8_t *lut, int classes, int target,
                    uint8_t *layer, uint8_t *rgb){
    int size=v->width*v->height;
    for (size_t i=0;i<n;++i){
        int label=labels ? labels[i] : 0;
        int sel=selected && selected[i];
        if (!(label|sel)) continue;
        if (label>=classes) return 0;
        if (!map && eligible && !eligible[i]) continue;
        int p=map ? map[i] : pixel(v,x[i],y[i]);
        if ((unsigned)p >= (unsigned)size) continue;
        int code=sel ? classes+(target>=0 && label && label!=target) : ranks[label];
        if (layer[p] < code) layer[p]=(uint8_t)code;
    }
    for (int j=0;j<size;++j){
        int code=layer[j];
        if (code){
            size_t q=(size_t)3*j;
            rgb[q]=lut[3*code];
            rgb[q+1]=lut[3*code+1];
            rgb[q+2]=lut[3*code+2];
        }
    }
    return 1;
}
