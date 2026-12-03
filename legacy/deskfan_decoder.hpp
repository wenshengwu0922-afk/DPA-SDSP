#ifndef DESKFAN_DECODER_HPP
#define DESKFAN_DECODER_HPP
// =====================================================================
//  Desk fan disassembly sequence planning — step-by-step feasibility decoder
//  Corresponds to Eqs. (2-2)~(2-20), (3-2)~(3-5), (3-7)(3-9)(3-13) of an earlier draft of the paper
//
//  [Operation atomicity] An operation is one physical action; when it is executed, all of its valid
//    liaisons are released at once, and the operation time, failure probability, and damage propagation are counted once;
//    geometric feasibility is judged for the whole L_o(t).
//
//  [Through-connectors] A through-connector is set in SMP as a blocker of its host components,
//    so the decoder naturally selects the connector before its hosts.
//  [Effect of the atomicity rule] This case contains multi-liaison operations with a common non-connector end point
//    (blade set, rear grille set, fixing ring 46, snap-fit 47, spring 27); one of their hosts may be selected
//    before the common end point; the atomicity rule then releases all liaisons of that operation at once,
//    so the operation time and damage are counted only once.
//
//  [Fast path]
//    decodePermutation() now calls decodePermutationFast();
//    the mathematics and the order of floating-point operations are identical to the original (bit-identical results); only the data structures differ:
//      - component/liaison/operation sets use 64-bit bitmasks (NP=52, NL=63, NO=44, all <= 64)
//      - SMP / SMN / SMD are converted to bitmasks in advance; freeBody / blkN / blkD change from
//        O(NP) loops to a few bitwise ANDs
//      - "which operations are blocked by DB" is computed once per step instead of for every component
//      - the component is chosen as the first removable one along the chromosome order (equivalent to building the full removable set and then choosing)
//      - stepEvaluate uses fixed arrays instead of dynamic std::map / vector allocation
//    The original is kept as decodePermutationRef() for comparison.
//    To force the original: #define DESKFAN_USE_REF_DECODER at compile time
//
//    Note: geometry/topology tables (SMP, BLOCK_N/D, end points/operations/directions of LIA) are cached at the first decoding;
//    if these data are modified while the program runs, call fastTables(true) to rebuild them.
//    Fl0, pi, Dm0, R, tBase, OPER, Wb, R_TIER are read on every call and can be modified freely.
// =====================================================================
#include "deskfan_data.h"
#include <array>
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>
#include <map>
#include <cstdint>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace deskfansolver {
using namespace deskfan;

static_assert(NP <= 64 && NL <= 64 && NO <= 64, "bitmask fast decoder requires NP, NL, NO <= 64");

// Counter of decoding calls — the computational budget in Section 3.8 of the earlier draft is measured by it
// thread_local: each thread keeps its own count when multi-threaded, avoiding data races
inline std::uint64_t& decodeCounter(){ static thread_local std::uint64_t c=0; return c; }

// ---- Model switches (for the "value of model elements" analysis in Chapter 4 of the earlier draft) ----
//  default = full model, bit-identical to the original; modify only single-threaded with no decoding in progress
//  phiMode : 0 = dynamic feedback of Eq. (2-8) (full model)
//            1 = static: Eq. (2-8) uses only the initial damage δ_i^0 (damage accumulated during disassembly does not feed back into the release failure rate)
//            2 = deterministic: φ ≡ 0 (non-destructive release always succeeds when geometrically feasible)
//  stopMode: 0 = best stopping point (full model)
//            1 = complete disassembly (k = n)
//            2 = stop at the last hazardous component (k = k_min; its position is determined by the search)
//            3 = shallowest disassembly: k = k_min and the objective minus M·k_min (M = 10·(ΣR_i+1)),
//                so the search first minimizes the number of components removed to reach the hazardous component, then compares profit;
//                the reported F includes the penalty; compute the actual profit with valueAtStop(X, X.kStar)
struct ModelSwitch { int phiMode = 0; int stopMode = 0; };
inline ModelSwitch& modelSwitch(){ static ModelSwitch s; return s; }

struct State {
    std::array<bool, NP+1>   inPart{};
    std::array<bool, NL+1>   inLia{};
    std::array<double, NP+1> Dm{};
    void init(){
        inPart.fill(false); inLia.fill(false); Dm.fill(0.0);
        for (int i=1;i<=NP;++i){ inPart[i]=true; Dm[i]=PART[i-1].Dm0; }
        for (int l=1;l<=NL;++l) inLia[l]=true;
    }
};

struct DecodedSolution {
    std::vector<int>    seq;
    std::vector<double> val, cost, pdPart, dmTrace;
    int    kMax=0, kMin=0, kStar=0;
    double F=-std::numeric_limits<double>::infinity();
    bool   valid=false;
};

// =====================================================================
//  Original (reference implementation) — kept unchanged
// =====================================================================

// ---- Geometric layer, Eqs. (2-3)(2-4)(2-5) ----
inline bool freeBody(int i,const State& S){
    for (int d=0;d<ND;++d){
        int s=0;
        for (int j=1;j<=NP;++j) if (j!=i && S.inPart[j]) s += SMP[d][i-1][j-1];
        if (s==0) return true;
    }
    return false;
}
inline int blkN(int l,const State& S){
    const auto& li=LIA[l-1];
    if (li.I_N==0) return 1;
    for (int d=0;d<ND;++d){
        if (!(li.DN & (1u<<d))) continue;
        int s=0;
        for (int j=1;j<=NP;++j)
            if (S.inPart[j] && j!=li.e1 && j!=li.e2) s += SMN()[d][l-1][j-1];
        if (s==0) return 0;
    }
    return 1;
}
inline int blkD(int l,const State& S){
    const auto& li=LIA[l-1];
    for (int d=0;d<ND;++d){
        if (!(li.DD & (1u<<d))) continue;
        int s=0;
        for (int j=1;j<=NP;++j)
            if (S.inPart[j] && j!=li.e1 && j!=li.e2) s += SMD()[d][l-1][j-1];
        if (s==0) return 0;
    }
    return 1;
}

// L_o(t): all currently valid liaisons of operation o (including those not connected to the removed component)
inline std::vector<int> liaisonsOfOp(int o,const State& S){
    std::vector<int> ls;
    for (const auto& l : LIA) if (S.inLia[l.id] && l.op==o) ls.push_back(l.id);
    return ls;
}
// 𝒪_i(t)
inline std::vector<int> opOfPart(int i,const State& S){
    std::array<bool,NO+1> seen{};
    for (const auto& l : LIA){
        if (!S.inLia[l.id]) continue;
        if (l.e1==i || l.e2==i) seen[l.op]=true;
    }
    std::vector<int> ops;
    for (int o=1;o<=NO;++o) if (seen[o]) ops.push_back(o);
    return ops;
}
// Eq. (2-6): operation-level blocking indicator
inline int ND_op(int o,const State& S){
    int x=0; for (int l:liaisonsOfOp(o,S)) x=std::max(x,blkN(l,S)); return x;
}
inline int DB_op(int o,const State& S){
    int x=0; for (int l:liaisonsOfOp(o,S)) x=std::max(x,blkD(l,S)); return x;
}
// Eqs. (2-8)(2-9): operation-level non-destructive failure probability
inline double FR_op(int o,const State& S){
    const int pm = modelSwitch().phiMode;
    if (pm==2) return 0.0;
    double ps=1.0;
    for (int l:liaisonsOfOp(o,S)){
        const auto& li=LIA[l-1];
        const double d1 = (pm==1) ? PART[li.e1-1].Dm0 : S.Dm[li.e1];
        const double d2 = (pm==1) ? PART[li.e2-1].Dm0 : S.Dm[li.e2];
        const double phi = 1.0-(1.0-li.Fl0)*(1.0-d1)*(1.0-d2);
        ps *= (1.0-phi);
    }
    return 1.0-ps;
}

// Eq. (2-7): removable set
inline std::vector<int> feasibleSet(const State& S){
    std::vector<int> om;
    for (int i=1;i<=NP;++i){
        if (!S.inPart[i] || !freeBody(i,S)) continue;
        bool ok=true;
        for (int o:opOfPart(i,S)) if (DB_op(o,S)!=0){ ok=false; break; }
        if (ok) om.push_back(i);
    }
    return om;
}

// ---- Single-step evaluation, Eqs. (2-8)~(2-15) ----
inline void stepEvaluate(int i,State& S,double& outCost,double& outVal,double& outPd){
    const auto ops = opOfPart(i,S);
    double cost = tBase(i);
    double prodNoDestr = 1.0;
    std::vector<double> PdOp(ops.size(),0.0);

    for (std::size_t m=0;m<ops.size();++m){
        const int    o  = ops[m];
        const int    nd = ND_op(o,S);
        const double FR = (nd==0) ? FR_op(o,S) : 0.0;
        const double Pd = nd + (1.0-nd)*FR;
        PdOp[m] = Pd;
        prodNoDestr *= (1.0-Pd);
        const auto& op = OPER[o-1];
        cost += (nd==0) ? (op.tND + FR*op.tD) : op.tD;
    }
    cost *= Wb;
    const double PdPart = 1.0 - prodNoDestr;

    std::array<double,NP+1> keep{}; keep.fill(1.0);
    for (std::size_t m=0;m<ops.size();++m){
        const int o = ops[m];
        std::map<int,std::vector<int>> byN;
        for (int l:liaisonsOfOp(o,S)){
            const auto& li = LIA[l-1];
            for (int j : {li.e1, li.e2})
                if (j!=i && S.inPart[j]) byN[j].push_back(l);
        }
        for (const auto& kv:byN){
            double pn=1.0;
            for (int l:kv.second) pn *= (1.0-LIA[l-1].pi);
            keep[kv.first] *= (1.0 - PdOp[m]*(1.0-pn));
        }
    }

    const auto& p = PART[i-1];
    double val;
    if (p.Haz==1) val = p.R*R_TIER[DP];
    else {
        const double dm = S.Dm[i];
        val = p.R*( PdPart*R_TIER[RC]
                  + (1.0-PdPart)*((1.0-dm)*R_TIER[RU] + dm*R_TIER[RM]) );
    }
    for (int j=1;j<=NP;++j)
        if (S.inPart[j] && j!=i && keep[j]<1.0)
            S.Dm[j] = 1.0-(1.0-S.Dm[j])*keep[j];

    outCost=cost; outVal=val; outPd=PdPart;
}

// ---- Stopping-point scan, Eqs. (3-3)~(3-5) ----
inline void scanStoppingPoint(DecodedSolution& X){
    const int n=(int)X.seq.size();
    if (n!=NP){ X.valid=false; X.F=-std::numeric_limits<double>::infinity(); return; }
    X.kMin=0;
    for (int t=1;t<=n;++t) if (PART[X.seq[t-1]-1].Haz==1) X.kMin=t;
    double best=-std::numeric_limits<double>::infinity(); int bk=X.kMin;
    const int sm = modelSwitch().stopMode;
    const int kLo = (sm==1) ? n : X.kMin;
    const int kHi = (sm==2 || sm==3) ? X.kMin : n;
    bk = kLo;
    for (int k=kLo;k<=kHi;++k){
        double f=0.0;
        for (int t=1;t<=k;++t) f += X.val[t-1]-X.cost[t-1];
        for (int t=k+1;t<=n;++t){
            const int i=X.seq[t-1];
            const double dm=X.dmTrace[(std::size_t)k*NP+(i-1)];
            f += (PART[i-1].Haz==1) ? PART[i-1].R*R_TIER[DP]
                                    : PART[i-1].R*(1.0-dm)*R_TIER[RC];
        }
        if (f>best){ best=f; bk=k; }
    }
    if (sm==3){
        double sumR=0.0; for (const auto& p : PART) sumR += std::fabs(p.R);
        best -= 10.0*(sumR+1.0)*X.kMin;
    }
    X.kStar=bk; X.F=best; X.valid=true;
}

// ---- Main decoding procedure (original), Eq. (3-2) ----
inline DecodedSolution decodePermutationRef(const std::vector<int>& chr){
    ++decodeCounter();
    DecodedSolution X;
    if ((int)chr.size()!=NP) return X;
    State S; S.init();
    X.dmTrace.reserve((std::size_t)(NP+1)*NP);
    for (int i=1;i<=NP;++i) X.dmTrace.push_back(S.Dm[i]);

    for (int t=1;t<=NP;++t){
        const auto om=feasibleSet(S);
        if (om.empty()) break;
        std::array<bool,NP+1> inOm{};
        for (int i:om) inOm[i]=true;
        int pick=-1;
        for (int g:chr) if (g>=1&&g<=NP&&S.inPart[g]&&inOm[g]){ pick=g; break; }
        if (pick<0) break;

        const auto ops = opOfPart(pick,S);
        double c,v,pd;
        stepEvaluate(pick,S,c,v,pd);
        X.seq.push_back(pick); X.cost.push_back(c); X.val.push_back(v); X.pdPart.push_back(pd);

        std::array<bool,NO+1> done{};
        for (int o:ops) done[o]=true;
        S.inPart[pick]=false;
        for (int l=1;l<=NL;++l)
            if (S.inLia[l] && (LIA[l-1].e1==pick || LIA[l-1].e2==pick || done[LIA[l-1].op]))
                S.inLia[l]=false;
        for (int i=1;i<=NP;++i) X.dmTrace.push_back(S.Dm[i]);
    }
    X.kMax=(int)X.seq.size();
    scanStoppingPoint(X);
    return X;
}

// =====================================================================
//  Fast path — bitmask implementation (bit-identical to the original)
// =====================================================================
namespace fastdec {

inline std::uint64_t bitOf(int idx1){ return std::uint64_t(1) << (idx1-1); }   // 1-based → bit
inline int popLowest(std::uint64_t& m){                                         // returns a 1-based index
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx; _BitScanForward64(&idx, m); m &= m-1; return int(idx)+1;
#else
    const int idx = __builtin_ctzll(m); m &= m-1; return idx+1;
#endif
}

struct Tables {
    std::array<std::array<std::uint64_t,NP+1>,ND> blkP{};   // blkP[d][i]: components blocking the removal of component i along d (excluding i)
    std::array<std::array<std::uint64_t,NL+1>,ND> blkNm{};  // e1, e2 already excluded
    std::array<std::array<std::uint64_t,NL+1>,ND> blkDm{};  // e1, e2 already excluded
    std::array<int,NO+1> opLiaCnt{};
    std::array<std::array<int,NL>,NO+1> opLias{};           // in LIA array order (= liaisonsOfOp order of the original)
    std::array<std::uint64_t,NO+1> opLiaMask{};
    std::array<std::uint64_t,NP+1> partLiaMask{};
    std::array<int,NL+1> liaOp{};
    std::uint64_t allParts=0, allLias=0;

    void build(){
        *this = Tables{};
        for (int i=1;i<=NP;++i) allParts |= bitOf(i);
        for (int l=1;l<=NL;++l) allLias  |= bitOf(l);
        for (int d=0;d<ND;++d)
            for (int i=1;i<=NP;++i)
                for (int j=1;j<=NP;++j)
                    if (j!=i && SMP[d][i-1][j-1]!=0) blkP[d][i] |= bitOf(j);
        const auto& MN=SMN(); const auto& MD=SMD();
        for (int l=1;l<=NL;++l){
            const auto& li=LIA[l-1];
            const std::uint64_t ex = ~(bitOf(li.e1) | bitOf(li.e2));
            for (int d=0;d<ND;++d){
                std::uint64_t mn=0, md=0;
                for (int j=1;j<=NP;++j){
                    if (MN[d][l-1][j-1]!=0) mn |= bitOf(j);
                    if (MD[d][l-1][j-1]!=0) md |= bitOf(j);
                }
                blkNm[d][l] = mn & ex;
                blkDm[d][l] = md & ex;
            }
        }
        for (const auto& li : LIA){             // LIA array order
            const int o=li.op, l=li.id;
            liaOp[l]=o;
            opLias[o][opLiaCnt[o]++]=l;
            opLiaMask[o] |= bitOf(l);
            partLiaMask[li.e1] |= bitOf(l);
            partLiaMask[li.e2] |= bitOf(l);
        }
    }
};

inline const Tables& fastTablesImpl(bool rebuild){
    static Tables T = [](){ Tables t; t.build(); return t; }();
    if (rebuild) T.build();   // call only single-threaded with no decoding in progress
    return T;
}

// Equivalent to freeBody of the original (SMP entries are non-negative)
inline bool freeBodyF(const Tables& T,int i,std::uint64_t inP){
    for (int d=0;d<ND;++d) if ((T.blkP[d][i] & inP)==0) return true;
    return false;
}
inline int blkNF(const Tables& T,int l,std::uint64_t inP){
    const auto& li=LIA[l-1];
    if (li.I_N==0) return 1;
    for (int d=0;d<ND;++d){
        if (!(li.DN & (1u<<d))) continue;
        if ((T.blkNm[d][l] & inP)==0) return 0;
    }
    return 1;
}
inline int blkDF(const Tables& T,int l,std::uint64_t inP){
    const auto& li=LIA[l-1];
    for (int d=0;d<ND;++d){
        if (!(li.DD & (1u<<d))) continue;
        if ((T.blkDm[d][l] & inP)==0) return 0;
    }
    return 1;
}
inline std::uint64_t opsOfPartF(const Tables& T,int i,std::uint64_t inL){
    std::uint64_t m = T.partLiaMask[i] & inL, ops=0;
    while (m){ const int l=popLowest(m); ops |= bitOf(T.liaOp[l]); }
    return ops;
}

} // namespace fastdec

inline const fastdec::Tables& fastTables(bool rebuild=false){ return fastdec::fastTablesImpl(rebuild); }

inline DecodedSolution decodePermutationFast(const std::vector<int>& chr){
    using namespace fastdec;
    ++decodeCounter();
    DecodedSolution X;
    if ((int)chr.size()!=NP) return X;
    const Tables& T = fastTables();
    const int phiMode = modelSwitch().phiMode;

    std::uint64_t inP = T.allParts, inL = T.allLias;
    std::array<double,NP+1> Dm{};
    for (int i=1;i<=NP;++i) Dm[i]=PART[i-1].Dm0;

    X.seq.reserve(NP); X.cost.reserve(NP); X.val.reserve(NP); X.pdPart.reserve(NP);
    X.dmTrace.reserve((std::size_t)(NP+1)*NP);
    for (int i=1;i<=NP;++i) X.dmTrace.push_back(Dm[i]);

    std::array<double,NP+1> keep{}, pnArr{};
    std::array<double,NO+1> PdOp{};
    std::array<int,NO> opList{};
    std::array<int,NL> lias{};

    for (int t=1;t<=NP;++t){
        // ---- set of operations blocked by DB in this step (DB_op != 0) ----
        std::uint64_t blockedOps=0;
        for (int o=1;o<=NO;++o){
            std::uint64_t act = T.opLiaMask[o] & inL;
            while (act){
                const int l=popLowest(act);
                if (blkDF(T,l,inP)){ blockedOps |= bitOf(o); break; }
            }
        }
        // ---- find the first removable component along the chromosome order (equivalent to feasibleSet + selection) ----
        int pick=-1;
        for (int g:chr){
            if (g<1 || g>NP || !(inP & bitOf(g))) continue;
            if (!freeBodyF(T,g,inP)) continue;
            if (opsOfPartF(T,g,inL) & blockedOps) continue;
            pick=g; break;
        }
        if (pick<0) break;

        // ---- single-step evaluation (same order of operations as stepEvaluate) ----
        const std::uint64_t opsMask = opsOfPartF(T,pick,inL);
        int nOps=0;
        { std::uint64_t m=opsMask; while (m) opList[nOps++]=popLowest(m); }   // ascending = opOfPart order of the original

        double cost = tBase(pick);
        double prodNoDestr = 1.0;
        for (int m=0;m<nOps;++m){
            const int o=opList[m];
            int nL=0;
            for (int k=0;k<T.opLiaCnt[o];++k){ const int l=T.opLias[o][k]; if (inL & bitOf(l)) lias[nL++]=l; }
            int nd=0;
            for (int k=0;k<nL;++k) nd=std::max(nd, blkNF(T,lias[k],inP));
            double FR=0.0;
            if (nd==0 && phiMode!=2){
                double ps=1.0;
                for (int k=0;k<nL;++k){
                    const auto& li=LIA[lias[k]-1];
                    const double d1 = (phiMode==1) ? PART[li.e1-1].Dm0 : Dm[li.e1];
                    const double d2 = (phiMode==1) ? PART[li.e2-1].Dm0 : Dm[li.e2];
                    const double phi = 1.0-(1.0-li.Fl0)*(1.0-d1)*(1.0-d2);
                    ps *= (1.0-phi);
                }
                FR = 1.0-ps;
            }
            const double Pd = nd + (1.0-nd)*FR;
            PdOp[m] = Pd;
            prodNoDestr *= (1.0-Pd);
            const auto& op = OPER[o-1];
            cost += (nd==0) ? (op.tND + FR*op.tD) : op.tD;
        }
        cost *= Wb;
        const double PdPart = 1.0 - prodNoDestr;

        keep.fill(1.0);
        for (int m=0;m<nOps;++m){
            const int o=opList[m];
            std::uint64_t touched=0;
            for (int k=0;k<T.opLiaCnt[o];++k){
                const int l=T.opLias[o][k];
                if (!(inL & bitOf(l))) continue;
                const auto& li=LIA[l-1];
                for (int j : {li.e1, li.e2}){
                    if (j==pick || !(inP & bitOf(j))) continue;
                    if (!(touched & bitOf(j))){ touched |= bitOf(j); pnArr[j]=1.0; }
                    pnArr[j] *= (1.0-li.pi);
                }
            }
            while (touched){
                const int j=popLowest(touched);
                keep[j] *= (1.0 - PdOp[m]*(1.0-pnArr[j]));
            }
        }

        const auto& p = PART[pick-1];
        double val;
        if (p.Haz==1) val = p.R*R_TIER[DP];
        else {
            const double dm = Dm[pick];
            val = p.R*( PdPart*R_TIER[RC]
                      + (1.0-PdPart)*((1.0-dm)*R_TIER[RU] + dm*R_TIER[RM]) );
        }
        for (int j=1;j<=NP;++j)
            if ((inP & bitOf(j)) && j!=pick && keep[j]<1.0)
                Dm[j] = 1.0-(1.0-Dm[j])*keep[j];

        X.seq.push_back(pick); X.cost.push_back(cost); X.val.push_back(val); X.pdPart.push_back(PdPart);

        // ---- Eq. (2-19): remove the component and release all liaisons connected to it and of executed operations ----
        std::uint64_t doneLias=0;
        for (int m=0;m<nOps;++m) doneLias |= T.opLiaMask[opList[m]];
        inP &= ~bitOf(pick);
        inL &= ~(T.partLiaMask[pick] | doneLias);
        for (int i=1;i<=NP;++i) X.dmTrace.push_back(Dm[i]);
    }
    X.kMax=(int)X.seq.size();
    scanStoppingPoint(X);
    return X;
}

// ---- Objective value f(S_X, k) for a given stopping point k (Eq. (2-1)/(3-3); same computation as scanStoppingPoint) ----
//  Used for "plan with the simplified model, evaluate with the full model": the decoded sequence of a permutation depends only on geometry,
//  so it can be re-decoded with the full model and evaluated at the k of the original plan
inline double valueAtStop(const DecodedSolution& X,int k){
    const int n=(int)X.seq.size();
    if (n!=NP || k<0 || k>n) return -std::numeric_limits<double>::infinity();
    double f=0.0;
    for (int t=1;t<=k;++t) f += X.val[t-1]-X.cost[t-1];
    for (int t=k+1;t<=n;++t){
        const int i=X.seq[t-1];
        const double dm=X.dmTrace[(std::size_t)k*NP+(i-1)];
        f += (PART[i-1].Haz==1) ? PART[i-1].R*R_TIER[DP]
                                : PART[i-1].R*(1.0-dm)*R_TIER[RC];
    }
    return f;
}

// ---- Public interface: the fast path is used by default ----
inline DecodedSolution decodePermutation(const std::vector<int>& chr){
#ifdef DESKFAN_USE_REF_DECODER
    return decodePermutationRef(chr);
#else
    return decodePermutationFast(chr);
#endif
}

// ---- State indicators, Eq. (3-13) ----
inline double idealNonHazardRUValue(){
    double v=0.0;
    for (int i=1;i<=NP;++i) if (PART[i-1].Haz==0) v += PART[i-1].R*R_TIER[RU];
    return v;
}
inline double actualNonHazardRecoveryValue(const DecodedSolution& X){
    if (!X.valid) return 0.0;
    double v=0.0;
    for (int t=1;t<=X.kStar;++t){ const int i=X.seq[t-1];
        if (PART[i-1].Haz==0) v += X.val[t-1]; }
    for (int t=X.kStar+1;t<=NP;++t){ const int i=X.seq[t-1];
        if (PART[i-1].Haz!=0) continue;
        const double dm=X.dmTrace[(std::size_t)X.kStar*NP+(i-1)];
        v += PART[i-1].R*(1.0-dm)*R_TIER[RC]; }
    return v;
}

// ---- Operator scoring, Eqs. (3-7)(3-9) ----
inline std::vector<int> chromosomePositions(const std::vector<int>& chr){
    std::vector<int> pos(NP+1,-1);
    for (int p=0;p<(int)chr.size();++p) if (chr[p]>=1&&chr[p]<=NP) pos[chr[p]]=p;
    return pos;
}
inline std::vector<int> decodedSteps(const DecodedSolution& X){
    std::vector<int> tau(NP+1,0);
    for (int t=1;t<=(int)X.seq.size();++t) tau[X.seq[t-1]]=t;
    return tau;
}
inline double damageSourceScore(const DecodedSolution& X,int part){
    if (!X.valid||part<1||part>NP) return 0.0;
    int t=0;
    for (int s=1;s<=(int)X.seq.size();++s) if (X.seq[s-1]==part){ t=s; break; }
    if (t<=0) return 0.0;
    double sc=0.0;
    const std::size_t b=(std::size_t)(t-1)*NP, a=(std::size_t)t*NP;
    for (int j=1;j<=NP;++j){ const double d=X.dmTrace[a+(j-1)]-X.dmTrace[b+(j-1)];
        if (d>0.0) sc+=d; }
    return sc;
}
inline double valueErosionScore(const DecodedSolution& X,int part){
    if (!X.valid||part<1||part>NP||PART[part-1].Haz!=0) return 0.0;
    int t=0;
    for (int s=1;s<=(int)X.seq.size();++s) if (X.seq[s-1]==part){ t=s; break; }
    if (t<=0) return 0.0;
    const double dm=X.dmTrace[(std::size_t)(t-1)*NP+(part-1)];
    return PART[part-1].R*(1.0-X.pdPart[t-1])*dm*(R_TIER[RU]-R_TIER[RM]);
}

} // namespace deskfansolver
#endif
