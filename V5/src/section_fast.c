/* Optional x64 Windows CPU implementation of alignment.project for one verified
   run. Build in a scratch x64 Native Tools Command Prompt:
   cl /nologo /O2 /MT /LD /fp:precise PATH\TO\section_fast.c /Fe:section_fast_x64.dll
   Copy only the DLL next to point_cache.py. Keep binary64 evaluation order,
   including convergence over the full run and piecewise interpolation.
*/
#include <stdint.h>
#include <math.h>
#include <stdlib.h>

#pragma fp_contract(off)

typedef struct { double x,y,z; int32_t intensity; uint32_t id; } Point;
typedef struct { double x,y,vx,vy,a,b,c,d,lu,lz,v0,v1; } Model;
typedef struct { double q, arc, u[4], z[4]; } Knot;
typedef struct { double p0[3], t0[3], p1[3], t1[3], pm[3], su,sz,ku,kz,eps; } Bounds;
typedef struct { double u,z,b,d,by,dz; } Frame;
typedef struct { double q0,u,q,lo,hi,next; int index,seg; } State;

static double side(const Point *p, const double *o, const double *t) {
    return (p->x-o[0])*t[0] + (p->y-o[1])*t[1] + (p->z-o[2])*t[2];
}

static int possible(const Point *p, const Model *m, const Bounds *w) {
    double du=fabs(-(p->x-w->pm[0])*m->vy+(p->y-w->pm[1])*m->vx)+w->su;
    double dz=fabs(p->z-w->pm[2])+w->sz;
    return !(w->ku*du+w->kz*dz < .95)
        || (side(p,w->p0,w->t0)>=-w->eps && side(p,w->p1,w->t1)<=w->eps);
}

/* Clipped searchsorted(q, side="right") - 1. Nearby Newton steps usually
   stay in the same polynomial, so no further search is needed. */
static int segment(const Knot *k, int nk, double q, int prev) {
    if (q>=k[prev].q && q<k[prev+1].q) return prev;
    int i=0,j=nk-1;
    while (j-i>1) {
        int mid=(i+j)/2;
        if (q<k[mid].q) j=mid;
        else i=mid;
    }
    return i;
}

static void spline(const double *p, double x, double outside, double *v, double *b, double *c) {
    *b=p[1]+x*(2*p[2]+3*p[3]*x);
    *v=p[0]+x*(p[1]+x*(p[2]+p[3]*x))+outside * (*b);
    *c=outside==0 ? 2*p[2]+6*p[3]*x : 0.;
}

static Frame curve(const Knot *k, int nk, double q, int *idx) {
    *idx=segment(k,nk,q,*idx);
    double qc=q<k[0].q ? k[0].q : (q>k[nk-1].q ? k[nk-1].q : q);
    double x=qc-k[*idx].q;
    Frame v;
    spline(k[*idx].u,x,q-qc,&v.u,&v.b,&v.by);
    spline(k[*idx].z,x,q-qc,&v.z,&v.d,&v.dz);
    return v;
}

static double arc(const Model *m, const Knot *k, int nk, int i, double q) {
    if (q<=k[0].q) return k[0].arc+(q-k[0].q)*m->v0;
    if (q>=k[nk-1].q) return k[nk-1].arc+(q-k[nk-1].q)*m->v1;
    double slope=(k[i+1].arc-k[i].arc)/(k[i+1].q-k[i].q);
    return slope*(q-k[i].q)+k[i].arc;
}

static double residual(const State *r, double q, double z, Frame v) {
    return (q-r->q0)+(v.u-r->u)*v.b+(v.z-z)*v.d;
}

/* Reuse the input buffer only after validation and convergence. Writes always
   move towards index zero. Each point retains its original 32-byte record. */
static void emit(Point *pts, int i, int j, double *out, int n, double s,
                 double du, double dz, double dq, double b, double d) {
    double nxy=sqrt(1+b*b);
    out[j]=s;
    out[j+n]=(du-b*dq)/nxy;
    out[j+2*n]=((1+b*b)*dz-d*(dq+b*du))/(nxy*sqrt(1+b*b+d*d));
    if (i!=j) pts[j]=pts[i];
}

__declspec(dllexport) int section_v1(const Model *m, const Knot *k, int nk,
                                    const Bounds *w, double lo, double hi,
                                    Point *pts, int n, double *out) {
    int size=0;
    if (n<1 || n>131072 || !m || !pts || !out) return -1;
    if (nk==0) {
        double b=m->b,d=m->d,den=1+b*b+d*d;
        for (int i=0;i<n;i++) {
            Point *p=pts+i;
            double x=p->x-m->x,y=p->y-m->y;
            double q0=x*m->vx+y*m->vy,u=-x*m->vy+y*m->vx;
            double q=(q0+b*(u-m->a)+d*(p->z-m->c))/den;
            double s=q*sqrt(den);
            if (s>=lo && s<=hi)
                emit(pts,i,size++,out,n,s,u-(m->a+b*q),p->z-(m->c+d*q),q0-q,b,d);
        }
        return size;
    }
    if (!k || !w || nk<2 || nk>4096) return -1;
    State *work=(State*)malloc(n*sizeof(State));
    if (!work) return -1;
    int count=0;
    for (int i=0;i<n;i++) {
        Point *p=pts+i;
        if (!possible(p,m,w)) continue;
        State *r=work+count++;
        double x=p->x-m->x,y=p->y-m->y;
        r->index=i; r->seg=count==1 ? 0 : (r-1)->seg;
        r->q=r->q0=x*m->vx+y*m->vy; r->u=-x*m->vy+y*m->vx;
        Frame v=curve(k,nk,r->q,&r->seg);
        double pad=(m->lu*fabs(r->u-v.u)+m->lz*fabs(p->z-v.z))
                     /(1-m->lu*m->lu-m->lz*m->lz)+1.e-7;
        r->lo=r->q0-pad; r->hi=r->q0+pad;
    }
    /* A single run-wide stop flag matches NumPy's any(abs(f)>1e-8). */
    for (int step=0;step<5;step++) {
        int stop=1;
        for (int j=0;j<count;j++) {
            State *r=work+j;
            double q=r->q, z=pts[r->index].z;
            Frame v=curve(k,nk,q,&r->seg);
            double f=residual(r,q,z,v);
            if (fabs(f)>1.e-8) stop=0;
            if (f<0) r->lo=q;
            if (f>0) r->hi=q;
            double slope=1+v.b*v.b+v.d*v.d+(v.u-r->u)*v.by+(v.z-z)*v.dz;
            double candidate=q-(fabs(slope)>1.e-12 ? f/slope : 0.);
            r->next=(candidate>=r->lo && candidate<=r->hi && slope>1.e-12)
                    ? candidate : (r->lo+r->hi)*.5;
        }
        if (stop) break;
        for (int j=0;j<count;j++) work[j].q=work[j].next;
    }
    for (int j=0;j<count;j++) {
        State *r=work+j;
        double z=pts[r->index].z,q=r->q;
        Frame v=curve(k,nk,q,&r->seg);
        if (fabs(residual(r,q,z,v))>1.e-7) {
            double left=r->lo, right=r->hi;
            for (int it=0;it<40;it++) {
                double mid=(left+right)*.5;
                Frame vm=curve(k,nk,mid,&r->seg);
                if (residual(r,mid,z,vm)<0) left=mid;
                else right=mid;
            }
            q=(left+right)*.5;
            v=curve(k,nk,q,&r->seg);
        }
        double s=arc(m,k,nk,r->seg,q);
        if (s>=lo && s<=hi)
            emit(pts,r->index,size++,out,n,s,r->u-v.u,z-v.z,r->q0-q,v.b,v.d);
    }
    free(work);
    return size;
}
