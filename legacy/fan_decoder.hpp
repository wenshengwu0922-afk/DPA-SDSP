#ifndef FAN_DECODER_HPP
#define FAN_DECODER_HPP
// =====================================================================
//  吊扇拆卸序列規劃 — 逐步可行性解碼器
//  對應論文式 (2-2)~(2-20)、(3-2)~(3-5)、(3-7)(3-9)(3-13)
//
//  【作業原子化】一項作業為一次實體動作，執行時其所轄之全部有效
//    liaison 同時解除，作業時間、失敗機率與損傷傳遞均僅計一次；
//    幾何可行性就整個 L_o(t) 判定。
//
//  【貫穿件處理】貫穿式連接件（本案例 5、6、11、12、19、20、21）
//    於零件干涉矩陣 SMP 中設為其宿主零件之阻擋者，使解碼器自然於
//    宿主之前選取連接件。連接件被選中時，其作業之全部 liaison 皆以
//    其為端點，由式(2-19) 之端點規則一次解除；因此本案例中原子化
//    規則不會額外解除任何 liaison，僅作為資料漏填時之安全網。
// =====================================================================
#include "fan_data.h"
#include <array>
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>
#include <map>
#include <cstdint>

namespace fansolver {
using namespace fan;

// 解碼呼叫次數計數器 —— 論文 3.8 之運算資源上限依此計量
inline std::uint64_t& decodeCounter(){ static std::uint64_t c=0; return c; }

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

// ---- 幾何層 式(2-3)(2-4)(2-5) ----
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

// L_o(t)：作業 o 當前仍有效之全部 liaison（含不與被拆零件相連者）
// 作業為一次實體動作，其幾何可行性、失敗機率與成本均就此集合判定。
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
// 式(2-6) 作業層阻礙指標：就 L_o(t) 全部 liaison 判定
// 一次實體動作須使其所轄之每一 liaison 皆可解除，故取最大值
inline int ND_op(int o,const State& S){
    int x=0; for (int l:liaisonsOfOp(o,S)) x=std::max(x,blkN(l,S)); return x;
}
inline int DB_op(int o,const State& S){
    int x=0; for (int l:liaisonsOfOp(o,S)) x=std::max(x,blkD(l,S)); return x;
}
// 式(2-8)(2-9) 作業層非破壞失敗機率：任一 liaison 失敗即整項作業轉破壞
inline double FR_op(int o,const State& S){
    double ps=1.0;
    for (int l:liaisonsOfOp(o,S)){
        const auto& li=LIA[l-1];
        const double phi = 1.0-(1.0-li.Fl0)*(1.0-S.Dm[li.e1])*(1.0-S.Dm[li.e2]);
        ps *= (1.0-phi);
    }
    return 1.0-ps;
}

// 式(2-7) 可拆集合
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

// ---- 單步評估 式(2-8)~(2-15) ----
inline void stepEvaluate(int i,State& S,double& outCost,double& outVal,double& outPd){
    const auto ops = opOfPart(i,S);
    double cost = tBase(i);          // τ_i^b 基礎移出時間
    double prodNoDestr = 1.0;
    std::vector<double> PdOp(ops.size(),0.0);

    for (std::size_t m=0;m<ops.size();++m){
        const int    o  = ops[m];
        const int    nd = ND_op(o,S);                   // 1 = 非破壞不可行
        const double FR = (nd==0) ? FR_op(o,S) : 0.0;   // 式(2-9)
        const double Pd = nd + (1.0-nd)*FR;             // 式(2-10)
        PdOp[m] = Pd;
        prodNoDestr *= (1.0-Pd);

        // 式(2-14)：作業為一次實體動作，時間全額計入且僅計一次
        // （執行後其全部 liaison 解除，後續零件不會再觸發同一作業）
        const auto& op = OPER[o-1];
        cost += (nd==0) ? (op.tND + FR*op.tD) : op.tD;
    }
    cost *= Wb;
    const double PdPart = 1.0 - prodNoDestr;            // 式(2-11)

    // 式(2-12)(2-13) 損傷傳遞：同一作業對同一鄰居之多條 liaison
    // 先合併條件受損機率，再乘一次破壞發生機率，避免重複計數
    std::array<double,NP+1> keep{}; keep.fill(1.0);
    for (std::size_t m=0;m<ops.size();++m){
        const int o = ops[m];
        std::map<int,std::vector<int>> byN;
        // 一次實體動作影響其所轄全部 liaison 之對端零件（被拆零件本身除外）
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

    // 式(2-15) 回收價值：使用移除前之 Dm_i
    const auto& p = PART[i-1];
    double val;
    if (p.Haz==1) val = p.R*R_TIER[DP];
    else {
        const double dm = S.Dm[i];
        val = p.R*( PdPart*R_TIER[RC]
                  + (1.0-PdPart)*((1.0-dm)*R_TIER[RU] + dm*R_TIER[RM]) );
    }
    // 式(2-13) 損傷更新
    for (int j=1;j<=NP;++j)
        if (S.inPart[j] && j!=i && keep[j]<1.0)
            S.Dm[j] = 1.0-(1.0-S.Dm[j])*keep[j];

    outCost=cost; outVal=val; outPd=PdPart;
}

// ---- 終止點掃描 式(3-3)~(3-5) ----
inline void scanStoppingPoint(DecodedSolution& X){
    const int n=(int)X.seq.size();
    if (n!=NP){ X.valid=false; X.F=-std::numeric_limits<double>::infinity(); return; }
    X.kMin=0;
    for (int t=1;t<=n;++t) if (PART[X.seq[t-1]-1].Haz==1) X.kMin=t;
    double best=-std::numeric_limits<double>::infinity(); int bk=X.kMin;
    for (int k=X.kMin;k<=n;++k){
        double f=0.0;
        for (int t=1;t<=k;++t) f += X.val[t-1]-X.cost[t-1];
        for (int t=k+1;t<=n;++t){                        // 式(2-16)
            const int i=X.seq[t-1];
            const double dm=X.dmTrace[(std::size_t)k*NP+(i-1)];
            f += (PART[i-1].Haz==1) ? PART[i-1].R*R_TIER[DP]
                                    : PART[i-1].R*(1.0-dm)*R_TIER[RC];
        }
        if (f>best){ best=f; bk=k; }
    }
    X.kStar=bk; X.F=best; X.valid=true;
}

// ---- 解碼主程序 式(3-2) ----
inline DecodedSolution decodePermutation(const std::vector<int>& chr){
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

        const auto ops = opOfPart(pick,S);               // 本步執行之作業集合
        double c,v,pd;
        stepEvaluate(pick,S,c,v,pd);
        X.seq.push_back(pick); X.cost.push_back(c); X.val.push_back(v); X.pdPart.push_back(pd);

        // 式(2-19)：移除零件，並解除「已執行作業」之全部 liaison
        std::array<bool,NO+1> done{};
        for (int o:ops) done[o]=true;                    // ops 為本步執行之作業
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

// ---- 狀態指標 式(3-13) ----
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

// ---- 算子評分 式(3-7)(3-9) ----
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

} // namespace fansolver
#endif
