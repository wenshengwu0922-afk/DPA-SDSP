#ifndef CASE1_FLASHLIGHT_H
#define CASE1_FLASHLIGHT_H
// =====================================================================
//  Case 1: flashlight (Table 6: n = 12, |L| = 11, |𝒪| = 11, H = {3})
//  Data source: Section 3.2, Table 3 (components), Table 4 (liaisons and operations), Appendix A (interference)
//  In this case each operation contains exactly one liaison (L_o = {l}); the operation-liaison correspondence
//  is converted by data/case_select.hpp into the common LIA[].op format of the three cases.
//  Notation (Table 2 <-> code fields)
//    component i : R = R_i (base recovery value), Haz = 1 means i ∈ H (hazardous component),
//                 Dm0 = δ_i⁰ (initial damage probability), tBase = τ_i^b (base removal time)
//    liaison l  : e1, e2 = E(l), op = operation o(l), I_N = ν_l (non-destructive removal possible),
//                 DN = D_l^N, DD = D_l^D (candidate direction masks), Fl0 = φ_l⁰, pi = π_l
//    operation o : tND = τ_o^N, tD = τ_o^D (non-destructive / destructive operation time)
//    interference : SMP[d][i][j] = Γ_ijd^P, SMN()[d][l][j] = Γ_ljd^N, SMD()[d][l][j] = Γ_ljd^D
//    economics  : Wb = w (unit time disassembly cost), R_TIER = (r₁, r₂, r₃, r₄) for RU, RM, RC, DP
//  All three cases use w = 0.15 and (r₁, r₂, r₃, r₄) = (1.00, 0.80, 0.60, −0.10) (Section 5.1).
// =====================================================================
#include <array>
#include <vector>
#include <string>

namespace case1_flashlight {

// ---------------------------------------------------------------------
//  Dimension constants
// ---------------------------------------------------------------------
constexpr int NP  = 12;   // number of components  N^P
constexpr int NL  = 11;   // number of liaisons    N^L
constexpr int NO  = 11;   // number of operations  |O|
constexpr int ND  = 6;    // number of directions  |D|

// Direction index: 0=X+, 1=X-, 2=Y+, 3=Y-, 4=Z+, 5=Z-
enum Dir { XP=0, XM=1, YP=2, YM=3, ZP=4, ZM=5 };
constexpr std::array<const char*, ND> DIR_NAME = {"X+","X-","Y+","Y-","Z+","Z-"};

// Direction mask (bitmask; bit d = 1 means the direction belongs to the candidate set)
constexpr unsigned MASK_XP   = 1u<<XP;
constexpr unsigned MASK_XM   = 1u<<XM;
constexpr unsigned MASK_AX   = MASK_XP | MASK_XM;                    // both axial directions
constexpr unsigned MASK_RAD  = (1u<<YP)|(1u<<YM)|(1u<<ZP)|(1u<<ZM);  // four radial directions
constexpr unsigned MASK_NONE = 0u;

// Recovery option index: 0=RU, 1=RM, 2=RC, 3=DP
enum Tier { RU=0, RM=1, RC=2, DP=3 };

// ---------------------------------------------------------------------
//  Table 3: flashlight component data                [dimension: n = 12]
// ---------------------------------------------------------------------
struct Part {
    int         id;        // component number (1-based)
    const char* name;
    const char* material;
    double      mass_g;    // mass (g)
    double      R;         // R_i      base recovery value (NT$)
    int         Haz;       // Haz_i    hazard indicator {0,1}
    double      Dm0;       // Dm_i^0   initial damage probability [0,1]
    double      tBase;     // t_i^base base removal time (s), from historical disassembly records
};

inline std::array<Part, NP> PART = {{
//   id  name          material        mass    R    Haz   Dm0   tBase
    { 1, "Push button cap",  "6061-T6 aluminum",      25.0,  20.0,  0,  0.10,  2.0 },
    { 2, "Tail cushion",     "Silicone",               3.0,   2.0,  0,  0.30,  1.6 },
    { 3, "Battery carrier",  "ABS plastic",           15.0,  15.0,  1,  0.20,  1.8 },  // hazardous component
    { 4, "Barrel",           "6061-T6 aluminum",      70.0,  60.0,  0,  0.10,  2.9 },
    { 5, "Retaining clip",   "Stainless steel sheet",  5.0,   8.0,  0,  0.15,  1.6 },
    { 6, "Contact spring",   "Nickel-plated steel",    2.0,   3.0,  0,  0.25,  1.5 },
    { 7, "Head body",        "6061-T6 aluminum",      45.0,  50.0,  0,  0.08,  2.4 },
    { 8, "Steel ball",       "Stainless steel",        0.5,   1.0,  0,  0.05,  1.5 },
    { 9, "Detent spring",    "Spring steel",           0.3,   1.0,  0,  0.12,  1.5 },
    {10, "Zoom ring",        "6061-T6 aluminum",      25.0,  30.0,  0,  0.12,  2.0 },
    {11, "Lens",             "PMMA",                   8.0,  12.0,  0,  0.15,  1.7 },
    {12, "Bezel",            "6061-T6 aluminum",      15.0,  18.0,  0,  0.10,  1.8 },
}};

// t_i^base base removal time (s): obtained from historical disassembly records, not derived from the mass
inline double tBase(int i) { return PART[i-1].tBase; }

// ---------------------------------------------------------------------
//  Table 4: flashlight liaison data                  [dimension: |L| = 11]
// ---------------------------------------------------------------------
struct Liaison {
    int         id;        // liaison number (1-based)
    int         e1, e2;    // E(l), the two end components (1-based)
    const char* type;      // joint type
    int         I_N;       // I_l^N   original property indicator {0,1}
    unsigned    DN;        // D_l^N   non-destructive candidate direction mask
    unsigned    DD;        // D_l^D   destructive candidate direction mask
    double      Fl0;       // Fl_l^0  base non-destructive failure probability [0,1] (not applicable when I_N = 0, set to -1)
    double      pi;        // pi_l    conditional damage probability of destructive removal [0,1]
};

inline std::array<Liaison, NL> LIA = {{
//   Derivation of Fl0: base rate of the joint type x corrosion exposure x process treatment x maintainability
//     base rate of the joint type: snap-fit 0.05, lock fit 0.08, bore constraint 0.10, clip 0.12, thread 0.15,
//                 coaxial sliding 0.15, in-hole constraint 0.15, press-fit 0.20
//     corrosion exposure  : sealed interior x1.0, exposed to air x1.5, battery compartment electrolyte x2.0
//     process treatment   : none x1.0, thread locker or sealant applied x1.5
//     maintainability     : designed for repeated user operation x0.7, assembled once at the factory x1.0
//   id  e1  e2  type          I_N  D^N            D^D        Fl0    pi
    { 1,  1,  2, "Press-fit",           1,  MASK_XM,      MASK_RAD,  0.21,  0.10 },  // 0.20x1.5x0.7 exposed rubber, user-accessible
    { 2,  1,  3, "Snap-fit",            1,  MASK_XM,      MASK_XM,   0.10,  0.25 },  // 0.05x2.0 battery compartment
    { 3,  1,  4, "Thread",              1,  MASK_AX,      MASK_RAD,  0.21,  0.20 },  // 0.15x2.0x0.7 battery compartment thread, user-accessible
    { 4,  4,  5, "Clip",                1,  MASK_XP,      MASK_RAD,  0.18,  0.08 },  // 0.12x1.5 exposed clip fatigue
    { 5,  4,  7, "Thread",              1,  MASK_AX,      MASK_RAD,  0.29,  0.35 },  // 0.15x1.3x1.5 thread locker + thermal cycling
    { 6,  6,  7, "Weld",                0,  MASK_NONE,    MASK_RAD, -1.00,  0.05 },  // destructive by nature
    { 7,  7,  8, "Bore constraint",     1,  MASK_RAD,     MASK_RAD,  0.10,  0.10 },  // 0.10x1.0 sealed interior
    { 8,  7,  9, "In-hole constraint",  1,  MASK_RAD,     MASK_RAD,  0.15,  0.10 },  // 0.15x1.0 spring entanglement
    { 9,  7, 10, "Coaxial sliding",     1,  MASK_XP,      MASK_RAD,  0.23,  0.20 },  // 0.15x1.5 exposed O-ring dried out
    {10, 10, 12, "Thread",              1,  MASK_AX,      MASK_RAD,  0.23,  0.22 },  // 0.15x1.5 exposed thread
    {11, 11, 12, "Lock fit",            1,  MASK_XM,      MASK_RAD,  0.12,  0.40 },  // 0.08x1.5 sealant
}};

// ---------------------------------------------------------------------
//  Table 4: flashlight operation data (τ_o^N, τ_o^D)  [dimension: |𝒪| = 11]
//  In this case each operation corresponds to a single liaison, so L_o = {l}
// ---------------------------------------------------------------------
struct Operation {
    int    id;             // operation number (1-based)
    int    liaison;        // liaison contained in L_o (1-based)
    double tND;            // t_o^ND non-destructive operation time (s); -1 if not applicable
    double tD;             // t_o^D  destructive operation time (s)
};

inline std::array<Operation, NO> OPER = {{
//   id  l    tND     tD
    { 1,  1,   5.0,  15.0 },
    { 2,  2,   8.0,  30.0 },
    { 3,  3,  15.0,  90.0 },
    { 4,  4,  10.0,  20.0 },
    { 5,  5,  20.0, 120.0 },
    { 6,  6,  -1.00,  156.25 },   // 6-7  weld: desoldering with an iron / cutting the spring leg, laborious
    { 7,  7,  50.00, 250.00 },   // 7-8  steel ball: magnetic pick-up or knocked out with a punch, in-hole work
    { 8,  8,  62.50, 281.25 },   // 7-9  detent spring: tweezers or drilling, the most laborious
    { 9,  9,  93.75, 375.00 },   // 7-10 zoom ring: overcome the detent spring force or cut
    {10, 10,  12.0,  80.0 },
    {11, 11,   5.0,  30.0 },
}};

// ---------------------------------------------------------------------
// ---------------------------------------------------------------------
//  Economic parameters (Section 5.1, identical for the three cases)
// ---------------------------------------------------------------------
inline double Wb = 0.15;   // w: unit time disassembly cost
inline std::array<double,4> R_TIER = {1.00,0.80,0.60, -0.10};  // RU, RM, RC, DP; shared by the three cases

// ---------------------------------------------------------------------
//  Component interference matrix SM^P           [dimension: NP x NP x ND = 12x12x6]
//  SMP[d][i][j] = 1 means component j blocks the removal of component i along direction d
//  0-based indices (component k corresponds to index k-1)
// ---------------------------------------------------------------------
// Table A.1: component removal interference Γ^P (SMP[d][i][j] = 1 means j blocks the removal of i along direction d)
constexpr std::array<std::array<std::array<int,NP>,NP>,ND> SMP = {{
// ---------------- d = 0 : X+ ----------------
{{
 {0,1,1,1,0,0,0,0,0,0,0,0},
 {0,0,0,1,0,0,0,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {1,1,1,1,1,0,1,1,1,1,1,1},
 {0,0,0,0,0,0,0,0,0,0,1,1},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,0,0,0,0,0,1},
 {0,0,0,0,0,0,0,0,0,0,0,1},
 {0,0,0,0,0,0,0,0,0,0,0,0},
}},
// ---------------- d = 1 : X- ----------------
{{
 {0,0,0,0,0,0,0,0,0,0,0,0},
 {1,0,0,0,0,0,0,0,0,0,0,0},
 {1,0,0,0,0,0,0,0,0,0,0,0},
 {1,1,0,0,0,0,0,0,0,0,0,0},
 {0,0,0,1,0,0,0,0,0,0,0,0},
 {0,0,0,1,0,0,0,0,0,0,0,0},
 {0,0,0,1,1,1,0,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
}},
// ---------------- d = 2 : Y+ ----------------
{{
 {0,1,1,0,0,0,0,0,0,0,0,0},
 {1,0,1,1,0,0,0,0,0,0,0,0},
 {1,1,0,1,0,0,0,0,0,0,0,0},
 {0,1,1,0,1,0,0,0,0,0,0,0},
 {0,0,0,1,0,0,0,0,0,0,0,0},
 {0,0,0,1,0,0,1,0,0,0,0,0},
 {0,0,0,1,0,1,0,1,1,1,0,0},
 {0,0,0,0,0,0,0,0,0,1,0,0},
 {0,0,0,0,0,0,0,1,0,1,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,1},
 {0,0,0,0,0,0,0,0,0,0,0,1},
 {0,0,0,0,0,0,0,0,0,1,1,0},
}},
// ---------------- d = 3 : Y- ----------------
{{
 {0,1,1,0,0,0,0,0,0,0,0,0},
 {1,0,1,1,0,0,0,0,0,0,0,0},
 {1,1,0,1,0,0,0,0,0,0,0,0},
 {0,1,1,0,1,0,0,0,0,0,0,0},
 {0,0,0,1,0,0,0,0,0,0,0,0},
 {0,0,0,1,0,0,1,0,0,0,0,0},
 {0,0,0,1,0,1,0,0,0,1,0,0},
 {0,0,0,0,0,0,1,0,1,1,0,0},
 {0,0,0,0,0,0,1,0,0,1,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,1},
 {0,0,0,0,0,0,0,0,0,0,0,1},
 {0,0,0,0,0,0,0,0,0,1,1,0},
}},
// ---------------- d = 4 : Z+ ----------------
{{
 {0,1,1,0,0,0,0,0,0,0,0,0},
 {1,0,1,1,0,0,0,0,0,0,0,0},
 {1,1,0,1,0,0,0,0,0,0,0,0},
 {0,1,1,0,1,1,1,0,0,0,0,0},
 {0,0,0,1,0,0,0,0,0,0,0,0},
 {0,0,0,1,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,0,1,1,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,1},
 {0,0,0,0,0,0,0,0,0,0,0,1},
 {0,0,0,0,0,0,0,0,1,0,1,0},
}},
// ---------------- d = 5 : Z- ----------------
{{
 {0,1,1,0,0,0,0,0,0,0,0,0},
 {1,0,1,1,0,0,0,0,0,0,0,0},
 {1,1,0,1,0,0,0,0,0,0,0,0},
 {0,1,1,0,1,1,1,0,0,0,0,0},
 {0,0,0,1,0,0,0,0,0,0,0,0},
 {0,0,0,1,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,0,1,1,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,0},
 {0,0,0,0,0,0,1,0,0,0,0,1},
 {0,0,0,0,0,0,0,0,0,0,0,1},
 {0,0,0,0,0,0,0,0,1,0,1,0},
}},
}};

// ---------------------------------------------------------------------
//  Liaison interference matrices SM^N / SM^D     [dimension: NL x NP x ND = 11x12x6]
//  given as sparse lists; entries not listed are 0
//  {liaison (1-based), direction mask, blocking component (1-based)}
// ---------------------------------------------------------------------
struct Block { int liaison; unsigned dirMask; int blocker; };

// Table A.2: non-destructive disassembly interference Γ^N (sparse input)
constexpr std::array<Block, 6> BLOCK_N = {{
    { 2, MASK_XM,  1},   // 1-3   blocked by push button cap
    { 7, MASK_RAD,10},   // 7-8   blocked by zoom ring
    { 8, MASK_RAD,10},   // 7-9   blocked by zoom ring
    { 8, MASK_RAD, 8},   // 7-9   blocked by steel ball
    { 9, MASK_XP, 12},   // 7-10  blocked by bezel
    {11, MASK_XM, 10},   // 11-12 blocked by zoom ring
}};

// Table A.3: destructive disassembly interference Γ^D (sparse input)
constexpr std::array<Block, 4> BLOCK_D = {{
    { 2, MASK_XM,  1},   // 1-3   blocked by push button cap
    { 6, MASK_RAD,10},   // 6-7   blocked by zoom ring
    { 7, MASK_RAD,10},   // 7-8   blocked by zoom ring
    { 8, MASK_RAD,10},   // 7-9   blocked by zoom ring
}};

// ---------------------------------------------------------------------
//  Expand the sparse lists into dense matrices
// ---------------------------------------------------------------------
using LiaMat = std::array<std::array<std::array<int,NP>,NL>,ND>;  // [d][l][j]

inline LiaMat buildLiaMat(const Block* blk, int n) {
    LiaMat M{};                       // all 0
    for (int k = 0; k < n; ++k)
        for (int d = 0; d < ND; ++d)
            if (blk[k].dirMask & (1u<<d))
                M[d][blk[k].liaison-1][blk[k].blocker-1] = 1;
    return M;
}
inline const LiaMat& SMN() { static LiaMat m = buildLiaMat(BLOCK_N.data(), (int)BLOCK_N.size()); return m; }
inline const LiaMat& SMD() { static LiaMat m = buildLiaMat(BLOCK_D.data(), (int)BLOCK_D.size()); return m; }

// ---------------------------------------------------------------------
//  Derived structures: derived from the liaison end points, no separate input needed
// ---------------------------------------------------------------------
// L^req_i  : liaisons connected to component i (full set, filtered by L(t) at run time)
inline std::vector<std::vector<int>> buildIncidence() {
    std::vector<std::vector<int>> inc(NP+1);
    for (const auto& l : LIA) { inc[l.e1].push_back(l.id); inc[l.e2].push_back(l.id); }
    return inc;
}
// Op_i : operations required to remove component i (one-to-one with liaisons in this case)
inline std::vector<std::vector<int>> buildOpOfPart() {
    auto inc = buildIncidence();
    std::vector<std::vector<int>> op(NP+1);
    for (int i = 1; i <= NP; ++i)
        for (int l : inc[i])
            for (const auto& o : OPER) if (o.liaison == l) op[i].push_back(o.id);
    return op;
}
// the other end component of liaison l
inline int otherEnd(int l, int i) { return LIA[l-1].e1 == i ? LIA[l-1].e2 : LIA[l-1].e1; }

} // namespace case1_flashlight
#endif
