#include <iostream>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cassert>
#include <filesystem>
#include <tuple>
#include <cstdlib>
#include <limits>
#include <functional> // Needed for std::function

using namespace std;
namespace fs = std::filesystem;

#ifndef PI
constexpr double PI = 3.14159265358979323846;
#endif

//-----------------------------------------------------
// Global constants and parameters
//-----------------------------------------------------
constexpr double Rgas  = 287.0;   // [J/(kg·K)]
constexpr double gamma = 1.4;
constexpr double L     = 1.0;     // domain length
static constexpr int ghost = 2;
const double CFL       = 0.7;  // CFL number for time step control
const double epsM      = 0.01;    // Minimum Mach number allowed
const double tolerance = 1e-12;
const double delta     = 1e-6;    // small number used in limiters, etc.

static_assert(ghost >= 2, "MUSCL reconstruction needs at least 2 ghost cells.");

// ======= MMS debug switches =======
bool g_use_clamps = false;          // OFF during MMS validation


//-----------------------------------------------------
// Primitive & Conserved
//-----------------------------------------------------
struct Primitive {
    double rho;  // density
    double u;    // x-velocity
    double v;    // y-velocity
    double P;    // pressure
};

struct Conserved {
    double rho;   // mass
    double rhou;  // x-momentum
    double rhov;  // y-momentum
    double E;     // total energy (per volume)
};

// Forward declarations for MUSCL functions
// CORRECTED Forward declarations for MUSCL functions
void muscl_reconstruct_i(const std::vector<std::vector<Primitive>>&, int, int, bool, double, bool, Primitive&, Primitive&);
void muscl_reconstruct_j(const std::vector<std::vector<Primitive>>&, int, int, bool, double, bool, Primitive&, Primitive&);
//-----------------------------------------------------
// Global arrays and sizes
//-----------------------------------------------------
int imax = 0, jmax = 0;
static std::vector<std::vector<Conserved>> U;
static std::vector<std::vector<Primitive>> V;

//-----------------------------------------------------
// Small helpers
//-----------------------------------------------------
inline double sq(double x) { return x*x; }

// Safe kinetic energy per *volume* from conserved
inline double KE_vol(const Conserved& Uc) {
    if (Uc.rho <= 0.0) return 0.0;
    return 0.5 * (sq(Uc.rhou) + sq(Uc.rhov)) / Uc.rho;
}

//-----------------------------------------------------
// Operators for Conserved
//-----------------------------------------------------
inline Conserved operator+(const Conserved& a, const Conserved& b) {
    return { a.rho + b.rho, a.rhou + b.rhou, a.rhov + b.rhov, a.E + b.E };
}
inline Conserved operator-(const Conserved& a, const Conserved& b) {
    return { a.rho - b.rho, a.rhou - b.rhou, a.rhov - b.rhov, a.E - b.E };
}
inline Conserved operator*(double s, const Conserved& b) {
    return { s*b.rho, s*b.rhou, s*b.rhov, s*b.E };
}
inline Conserved operator/(const Conserved& a, double s) {
    return { a.rho/s, a.rhou/s, a.rhov/s, a.E/s };
}
inline Conserved& operator+=(Conserved& a, const Conserved& b) {
    a.rho  += b.rho;  a.rhou += b.rhou;  a.rhov += b.rhov;  a.E += b.E; return a;
}
inline Conserved& operator-=(Conserved& a, const Conserved& b) {
    a.rho  -= b.rho;  a.rhou -= b.rhou;  a.rhov -= b.rhov;  a.E -= b.E; return a;
}



//-----------------------------------------------------
// Physical bounds (primitives)
//-----------------------------------------------------
constexpr double RHO_MIN = 1e-6, RHO_MAX = 10.0;
constexpr double U_MIN   = -2e3, U_MAX   =  2e3;
constexpr double V_MIN   = -2e3, V_MAX   =  2e3;
constexpr double P_MIN   = 1e-8, P_MAX   =  1e7;

// "Loose" bounds for conserved (used for ρ and momenta only)
// Energy is clamped with a *kinetic-energy-aware* floor/ceiling below.
constexpr double U1_MIN = 0.5*RHO_MIN,  U1_MAX = 2.0*RHO_MAX;
constexpr double U2_MIN = U1_MIN*U_MIN, U2_MAX = U1_MAX*U_MAX;  // ρu
constexpr double U3_MIN = U1_MIN*V_MIN, U3_MAX = U1_MAX*V_MAX;  // ρv

//-----------------------------------------------------
// Clamp helpers (with short, informative logs)
//-----------------------------------------------------
void ApplyLimitsToPrimitive(const std::string& when,
                            std::vector<std::vector<Primitive>>& Varr)
{
    if (Varr.empty()) return;
    const int ni = (int)Varr.size(), nj = (int)Varr[0].size();

    std::vector<std::pair<int,int>> examples;
    examples.reserve(5);

    for (int i = 0; i < ni; ++i) {
        for (int j = 0; j < nj; ++j) {
            bool clamped = false;
            auto& c = Varr[i][j];

            double r = std::clamp(c.rho, RHO_MIN, RHO_MAX); clamped |= (r != c.rho); c.rho = r;
            double u = std::clamp(c.u,   U_MIN,   U_MAX);   clamped |= (u != c.u);   c.u   = u;
            double v = std::clamp(c.v,   V_MIN,   V_MAX);   clamped |= (v != c.v);   c.v   = v;
            double p = std::clamp(c.P,   P_MIN,   P_MAX);   clamped |= (p != c.P);   c.P   = p;

            if (clamped && examples.size() < 5) examples.emplace_back(i, j);
        }
    }

    if (!examples.empty()) {
        std::cerr << "[WARNING] Clamped primitive vars"
                  << (when.empty() ? "" : " (" + when + ")")
                  << " in " << examples.size() << " cell(s), e.g. ";
        for (auto [i,j] : examples) std::cerr << "(" << i << "," << j << ") ";
        if (examples.size() == 5) std::cerr << "…";
        std::cerr << "\n";
    }
}

void ApplyLimitsToConserved(const std::string& when,
                            std::vector<std::vector<Conserved>>& Uarr)
{
    if (Uarr.empty()) return;
    const int ni = (int)Uarr.size(), nj = (int)Uarr[0].size();

    std::vector<std::pair<int,int>> examples;
    examples.reserve(5);

    for (int i = 0; i < ni; ++i) {
        for (int j = 0; j < nj; ++j) {
            bool clamped = false;
            auto& c = Uarr[i][j];

            // 1) Clamp density & momenta with broad box bounds
            double rho  = std::clamp(c.rho,  U1_MIN, U1_MAX); clamped |= (rho  != c.rho);  c.rho  = rho;
            double rhou = std::clamp(c.rhou, U2_MIN, U2_MAX); clamped |= (rhou != c.rhou); c.rhou = rhou;
            double rhov = std::clamp(c.rhov, U3_MIN, U3_MAX); clamped |= (rhov != c.rhov); c.rhov = rhov;

            // 2) Clamp *energy* with a kinetic-energy-aware floor/ceiling:
            //    E >= KE + P_MIN/(γ-1),  E <= KE + P_MAX/(γ-1)
            const double ke   = KE_vol(c);
            const double Emin = ke + P_MIN/(gamma - 1.0);
            const double Emax = ke + P_MAX/(gamma - 1.0);
            double Enew = std::clamp(c.E, Emin, Emax);
            clamped |= (Enew != c.E);
            c.E = Enew;

            if (clamped && examples.size() < 5) examples.emplace_back(i, j);
        }
    }

    if (!examples.empty()) {
        std::cerr << "[WARNING] Clamped conserved vars"
                  << (when.empty() ? "" : " (" + when + ")")
                  << " in " << examples.size() << " cell(s), e.g. ";
        for (auto [i,j] : examples) std::cerr << "(" << i << "," << j << ") ";
        if (examples.size() == 5) std::cerr << "…";
        std::cerr << "\n";
    }
}

//-----------------------------------------------------
// W ↔ U conversions (cell-wise, correct & consistent)
//-----------------------------------------------------
inline Conserved PrimitiveToConserved(const Primitive& W) {
    const double q2 = W.u*W.u + W.v*W.v;
    return {
        W.rho,
        W.rho * W.u,
        W.rho * W.v,
        W.P / (gamma - 1.0) + 0.5 * W.rho * q2
    };
}

inline Primitive ConservedToPrimitive(const Conserved& Uc) {
    Primitive W{};

    W.rho = Uc.rho;
    if (W.rho <= 1e-12) { // vacuum guard
        W.u = 0.0; W.v = 0.0; W.P = P_MIN;
        return W;
    }

    W.u = Uc.rhou / W.rho;
    W.v = Uc.rhov / W.rho;

    // E = p/(γ-1) + ½ρ(u²+v²)  ⇒  p = (γ-1)*(E - KE_vol)
    const double p = (gamma - 1.0) * (Uc.E - KE_vol(Uc));
    W.P = (p > P_MIN) ? p : P_MIN;  // enforce positivity

    return W;
}

//-----------------------------------------------------
// Global conversions
//-----------------------------------------------------
void GlobalConservedToPrimitive() {
    const int Ni = imax + 2*ghost, Nj = jmax + 2*ghost;
    V.assign(Ni, std::vector<Primitive>(Nj));
    for (int i = 0; i < Ni; ++i)
        for (int j = 0; j < Nj; ++j)
            V[i][j] = ConservedToPrimitive(U[i][j]);

    if (g_use_clamps) ApplyLimitsToPrimitive("after U→V", V);
}

void GlobalPrimitiveToConserved() {
    const int Ni = imax + 2*ghost, Nj = jmax + 2*ghost;
    U.assign(Ni, std::vector<Conserved>(Nj));
    for (int i = 0; i < Ni; ++i)
        for (int j = 0; j < Nj; ++j)
            U[i][j] = PrimitiveToConserved(V[i][j]);

    if (g_use_clamps) ApplyLimitsToConserved("after V→U", U);

}


// ---------- Vector type + operators ----------
struct Vec { double x, y; };

inline Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y}; }
inline Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y}; }
inline Vec operator*(double s, Vec a) { return {s*a.x, s*a.y}; }
inline Vec operator*(Vec a, double s) { return {s*a.x, s*a.y}; }

inline double dot(Vec a, Vec b){ return a.x*b.x + a.y*b.y; }
inline double norm(Vec a){ return std::hypot(a.x, a.y); }
inline Vec    unit(Vec a){ double n = norm(a); return (n>0) ? (1.0/n)*a : Vec{1,0}; }

// Reflect vector d across a line with tangent t (t can be non‑unit)
inline Vec reflectAcrossTangent(Vec d, Vec t){
    t = unit(t);
    double proj = dot(t, d);
    // d_ref = 2*(t·d)*t - d
    return 2.0*proj*t - d;
}

inline double tri_area(double xa,double ya,double xb,double yb,double xc,double yc){
    return 0.5 * std::abs((xb - xa)*(yc - ya) - (yb - ya)*(xc - xa));
}

static Vec boundaryTangentJ(const std::vector<std::vector<double>>& X,
                            const std::vector<std::vector<double>>& Y,
                            int ib, int j, int jmin, int jmax)
{
    if (j>jmin && j<jmax) return unit({ X[ib][j+1]-X[ib][j-1], Y[ib][j+1]-Y[ib][j-1] });
    if (j==jmin && j+1<=jmax) return unit({ X[ib][j+1]-X[ib][j], Y[ib][j+1]-Y[ib][j] });
    if (j==jmax && j-1>=jmin) return unit({ X[ib][j]-X[ib][j-1], Y[ib][j]-Y[ib][j-1] });
    return {1,0};
}
static Vec boundaryTangentI(const std::vector<std::vector<double>>& X,
                            const std::vector<std::vector<double>>& Y,
                            int i, int jb, int imin, int imax)
{
    if (i>imin && i<imax) return unit({ X[i+1][jb]-X[i-1][jb], Y[i+1][jb]-Y[i-1][jb] });
    if (i==imin && i+1<=imax) return unit({ X[i+1][jb]-X[i][jb], Y[i+1][jb]-Y[i][jb] });
    if (i==imax && i-1>=imin) return unit({ X[i][jb]-X[i-1][jb], Y[i][jb]-Y[i-1][jb] });
    return {1,0};
}

#define GEOMETRIC_MIRROR 0

// Input: interior nodes Xn,Yn of size Ni_nodes x Nj_nodes
// Output: Xg,Yg of size (Ni_nodes+2g) x (Nj_nodes+2g) with ghosts filled
static void buildGhostNodes(
    const std::vector<std::vector<double>>& Xn,
    const std::vector<std::vector<double>>& Yn,
    int imax, int jmax, int g,
    std::vector<std::vector<double>>& Xg,
    std::vector<std::vector<double>>& Yg)
{
    const int Ni = imax+1, Nj = jmax+1;
    Xg.assign(Ni+2*g, std::vector<double>(Nj+2*g));
    Yg.assign(Ni+2*g, std::vector<double>(Nj+2*g));

    // copy interior to center
    for (int j=0;j<Nj;++j)
      for (int i=0;i<Ni;++i){
        Xg[i+g][j+g]=Xn[i][j];
        Yg[i+g][j+g]=Yn[i][j];
      }

#if !GEOMETRIC_MIRROR
    // ---------- Index-space mirror (simple) ----------
    // Left/right belts
    for (int j=g;j<g+Nj;++j)
      for (int q=1;q<=g;++q){
        Xg[g-q][j]       = 2*Xg[g][j]       - Xg[g+q][j];
        Yg[g-q][j]       = 2*Yg[g][j]       - Yg[g+q][j];
        Xg[g+Ni-1+q][j]  = 2*Xg[g+Ni-1][j]  - Xg[g+Ni-1-q][j];
        Yg[g+Ni-1+q][j]  = 2*Yg[g+Ni-1][j]  - Yg[g+Ni-1-q][j];
      }
    // Bottom/top belts
    for (int i=0;i<Ni+2*g;++i)
      for (int q=1;q<=g;++q){
        Xg[i][g-q]       = 2*Xg[i][g]       - Xg[i][g+q];
        Yg[i][g-q]       = 2*Yg[i][g]       - Yg[i][g+q];
        Xg[i][g+Nj-1+q]  = 2*Xg[i][g+Nj-1]  - Xg[i][g+Nj-1-q];
        Yg[i][g+Nj-1+q]  = 2*Yg[i][g+Nj-1]  - Yg[i][g+Nj-1-q];
      }
#else
    // ---------- Geometric mirror (reflect across boundary polyline) ----------
    const int iMin=g, iMax=g+Ni-1, jMin=g, jMax=g+Nj-1;

    // Left boundary (i=iMin)
    for (int j=jMin;j<=jMax;++j){
        Vec Pb{Xg[iMin][j],Yg[iMin][j]};
        Vec t = boundaryTangentJ(Xg,Yg,iMin,j,jMin,jMax);
        for (int k=1;k<=g;++k){
            Vec Pin{Xg[iMin+k][j],Yg[iMin+k][j]};
            Vec d  = Pin - Pb;
            Vec Pg = Pb + reflectAcrossTangent(d, t);
            Xg[iMin-k][j]=Pg.x; Yg[iMin-k][j]=Pg.y;
        }
    }
    // Right boundary (i=iMax)
    for (int j=jMin;j<=jMax;++j){
        Vec Pb{Xg[iMax][j],Yg[iMax][j]};
        Vec t = boundaryTangentJ(Xg,Yg,iMax,j,jMin,jMax);
        for (int k=1;k<=g;++k){
            Vec Pin{Xg[iMax-k][j],Yg[iMax-k][j]};
            Vec d  = Pin - Pb;
            Vec Pg = Pb + reflectAcrossTangent(d, t);
            Xg[iMax+k][j]=Pg.x; Yg[iMax+k][j]=Pg.y;
        }
    }
    // Bottom boundary (j=jMin)
    for (int i=iMin;i<=iMax;++i){
        Vec Pb{Xg[i][jMin],Yg[i][jMin]};
        Vec t = boundaryTangentI(Xg,Yg,i,jMin,iMin,iMax);
        for (int k=1;k<=g;++k){
            Vec Pin{Xg[i][jMin+k],Yg[i][jMin+k]};
            Vec d  = Pin - Pb;
            Vec Pg = Pb + reflectAcrossTangent(d, t);
            Xg[i][jMin-k]=Pg.x; Yg[i][jMin-k]=Pg.y;
        }
    }
    // Top boundary (j=jMax)
    for (int i=iMin;i<=iMax;++i){
        Vec Pb{Xg[i][jMax],Yg[i][jMax]};
        Vec t = boundaryTangentI(Xg,Yg,i,jMax,iMin,iMax);
        for (int k=1;k<=g;++k){
            Vec Pin{Xg[i][jMax-k],Yg[i][jMax-k]};
            Vec d  = Pin - Pb;
            Vec Pg = Pb + reflectAcrossTangent(d, t);
            Xg[i][jMax+k]=Pg.x; Yg[i][jMax+k]=Pg.y;
        }
    }
#endif
}

// Cell centers (imax+2g x jmax+2g)
static void buildCellCentersFromNodesGhost(
    const std::vector<std::vector<double>>& Xg,
    const std::vector<std::vector<double>>& Yg,
    int imax, int jmax, int g,
    std::vector<std::vector<double>>& x_cell,
    std::vector<std::vector<double>>& y_cell)
{
    x_cell.assign(imax+2*g, std::vector<double>(jmax+2*g));
    y_cell.assign(imax+2*g, std::vector<double>(jmax+2*g));
    for (int j=0;j<jmax+2*g;++j)
      for (int i=0;i<imax+2*g;++i){
        double x00=Xg[i][j],     y00=Yg[i][j];
        double x10=Xg[i+1][j],   y10=Yg[i+1][j];
        double x11=Xg[i+1][j+1], y11=Yg[i+1][j+1];
        double x01=Xg[i][j+1],   y01=Yg[i][j+1];
        x_cell[i][j] = 0.25*(x00+x10+x11+x01);
        y_cell[i][j] = 0.25*(y00+y10+y11+y01);
      }
}

// Face lengths ("areas") and outward normals
static void computeFaceGeomFromNodesGhost(
    const std::vector<std::vector<double>>& Xg,
    const std::vector<std::vector<double>>& Yg,
    int imax, int jmax, int g,
    std::vector<std::vector<double>>& A_face_i,
    std::vector<std::vector<double>>& nx_face_i,
    std::vector<std::vector<double>>& ny_face_i,
    std::vector<std::vector<double>>& A_face_j,
    std::vector<std::vector<double>>& nx_face_j,
    std::vector<std::vector<double>>& ny_face_j)
{
    // i-faces: (imax+1+2g) x (jmax+2g)
    A_face_i.assign(imax+1+2*g, std::vector<double>(jmax+2*g));
    nx_face_i.assign(imax+1+2*g, std::vector<double>(jmax+2*g));
    ny_face_i.assign(imax+1+2*g, std::vector<double>(jmax+2*g));
    for (int j=0;j<jmax+2*g;++j)
      for (int i=0;i<imax+1+2*g;++i){
        double dx = Xg[i][j+1]-Xg[i][j];
        double dy = Yg[i][j+1]-Yg[i][j];
        double L  = std::hypot(dx,dy);
        A_face_i[i][j]=L;
        // outward normal w.r.t. "left" cell (i-1): rotate CCW → (dy,-dx)/L
        nx_face_i[i][j] = (L>0)?  dy/L : 0.0;
        ny_face_i[i][j] = (L>0)? -dx/L : 0.0;
      }

    // j-faces: (imax+2g) x (jmax+1+2g)
    A_face_j.assign(imax+2*g, std::vector<double>(jmax+1+2*g));
    nx_face_j.assign(imax+2*g, std::vector<double>(jmax+1+2*g));
    ny_face_j.assign(imax+2*g, std::vector<double>(jmax+1+2*g));
    for (int j=0;j<jmax+1+2*g;++j)
      for (int i=0;i<imax+2*g;++i){
        double dx = Xg[i+1][j]-Xg[i][j];
        double dy = Yg[i+1][j]-Yg[i][j];
        double L  = std::hypot(dx,dy);
        A_face_j[i][j]=L;
        // outward normal w.r.t. "bottom" cell (j-1): rotate CW → (-dy,dx)/L
        nx_face_j[i][j] = (L>0)? -dy/L : 0.0;
        ny_face_j[i][j] = (L>0)?  dx/L : 0.0;
      }
}

// Cell areas (imax+2g x jmax+2g)
static void buildCellAreasFromNodesGhost(
    const std::vector<std::vector<double>>& Xg,
    const std::vector<std::vector<double>>& Yg,
    int imax, int jmax, int g,
    std::vector<std::vector<double>>& cellVol)
{
    cellVol.assign(imax+2*g, std::vector<double>(jmax+2*g));
    for (int j=0;j<jmax+2*g;++j)
      for (int i=0;i<imax+2*g;++i){
        double x00=Xg[i][j],     y00=Yg[i][j];
        double x10=Xg[i+1][j],   y10=Yg[i+1][j];
        double x11=Xg[i+1][j+1], y11=Yg[i+1][j+1];
        double x01=Xg[i][j+1],   y01=Yg[i][j+1];
        cellVol[i][j] = tri_area(x00,y00,x10,y10,x11,y11)
                      + tri_area(x00,y00,x11,y11,x01,y01);
      }
}

// Nodal coordinates (no ghosts)
// Keep these as they are. They will store the grid WITH ghosts after the reader runs.
std::vector<std::vector<double>> x_node;
std::vector<std::vector<double>> y_node;

// ADD these two new global variables to store the interior-only grid
std::vector<std::vector<double>> x_node_interior;
std::vector<std::vector<double>> y_node_interior;

void readCurviMeshFromFile(
    const std::string& path,
    std::vector<std::vector<double>>& x_cell_out,   // (imax+2g) x (jmax+2g)
    std::vector<std::vector<double>>& y_cell_out,   // (imax+2g) x (jmax+2g)
    std::vector<std::vector<double>>& A_face_i_out, // (imax+1+2g) x (jmax+2g)
    std::vector<std::vector<double>>& A_face_j_out, // (imax+2g)   x (jmax+1+2g)
    std::vector<std::vector<double>>& nx_face_i_out,
    std::vector<std::vector<double>>& ny_face_i_out,
    std::vector<std::vector<double>>& nx_face_j_out,
    std::vector<std::vector<double>>& ny_face_j_out,
    std::vector<std::vector<double>>& cellVolume_out,
    double& xmin, double& xmax, double& ymin, double& ymax,
    double& dx_approx, double& dy_approx)
{
    std::ifstream in(path);
    if (!in) { std::cerr << "[ERROR] Cannot open mesh: " << path << "\n"; std::exit(EXIT_FAILURE); }

    int nz, Ni_nodes, Nj_nodes, kplanes;
    in >> nz >> Ni_nodes >> Nj_nodes >> kplanes;
    if (!(nz==1 && kplanes>=1)) { std::cerr << "[ERROR] Bad .grd header\n"; std::exit(EXIT_FAILURE); }

    imax = Ni_nodes - 1;
    jmax = Nj_nodes - 1;

    std::vector<std::vector<double>> Xn(Ni_nodes, std::vector<double>(Nj_nodes));
    std::vector<std::vector<double>> Yn(Ni_nodes, std::vector<double>(Nj_nodes));
    double tmp;

    // X planes
    for (int k=0;k<kplanes;++k)
      for (int j=0;j<Nj_nodes;++j)
        for (int i=0;i<Ni_nodes;++i){
            in >> tmp; if (k==0) Xn[i][j]=tmp;
        }
    // Y planes
    for (int k=0;k<kplanes;++k)
      for (int j=0;j<Nj_nodes;++j)
        for (int i=0;i<Ni_nodes;++i){
            in >> tmp; if (k==0) Yn[i][j]=tmp;
        }
    // Z planes (ignored)
    for (int k=0;k<kplanes;++k)
      for (int j=0;j<Nj_nodes;++j)
        for (int i=0;i<Ni_nodes;++i) in >> tmp;

    // bounds (diag)
    xmin=xmax=Xn[0][0]; ymin=ymax=Yn[0][0];
    for (int j=0;j<Nj_nodes;++j)
      for (int i=0;i<Ni_nodes;++i){
        xmin=std::min(xmin,Xn[i][j]); xmax=std::max(xmax,Xn[i][j]);
        ymin=std::min(ymin,Yn[i][j]); ymax=std::max(ymax,Yn[i][j]);
      }
    dx_approx = (imax>0)? (xmax-xmin)/double(imax) : 0.0;
    dy_approx = (jmax>0)? (ymax-ymin)/double(jmax) : 0.0;

    x_node_interior = Xn;
    y_node_interior = Yn;

    // 1) Build ghosted nodes
    std::vector<std::vector<double>> Xg, Yg;
    buildGhostNodes(Xn,Yn,imax,jmax,ghost,Xg,Yg);

    // (Optional: keep copies if you want to inspect/plot)
    x_node = Xg; y_node = Yg;  // now WITH ghosts

    // 2) Geometry from ghosted nodes
    buildCellCentersFromNodesGhost(Xg,Yg,imax,jmax,ghost, x_cell_out, y_cell_out);
    computeFaceGeomFromNodesGhost(Xg,Yg,imax,jmax,ghost,
                                  A_face_i_out,nx_face_i_out,ny_face_i_out,
                                  A_face_j_out,nx_face_j_out,ny_face_j_out);
    buildCellAreasFromNodesGhost(Xg,Yg,imax,jmax,ghost, cellVolume_out);

    std::cout << "[READ] nodes(int): " << Ni_nodes << " x " << Nj_nodes
              << "  => cells: " << imax << " x " << jmax
              << "  (ghost=" << ghost << ")\n";
}



// -- AIRFOIL CHANGE -- New freestream parameters for a subsonic/transonic case

const double P_inf     = 65855.8;
const double T_inf     = 300.0;
const double M_inf     = 0.84;
const double alpha_deg = 0.0;



void initializeAirfoilFlow()
{
    const int I = imax + 2*ghost;
    const int J = jmax + 2*ghost;

    // 1. Calculate freestream primitive state including angle of attack
    const double alpha_rad = alpha_deg * PI / 180.0;
    const double rho_inf = P_inf / (Rgas * T_inf);
    const double a_inf   = std::sqrt(gamma * Rgas * T_inf);
    const double V_inf   = M_inf * a_inf;
    const double u_inf   = V_inf * std::cos(alpha_rad);
    const double v_inf   = V_inf * std::sin(alpha_rad);

    Primitive V_freestream = {rho_inf, u_inf, v_inf, P_inf};

    // 2. Resize and fill the global solution vectors
    V.assign(I, std::vector<Primitive>(J));
    for (int j = 0; j < J; ++j) {
        for (int i = 0; i < I; ++i) {
            V[i][j] = V_freestream;
        }
    }

    // 3. Create the conserved variable array U
    GlobalPrimitiveToConserved();

    std::cout << "[INIT] Airfoil flow field initialized:"
              << "\n       M=" << M_inf << ", alpha=" << alpha_deg << " deg, P=" << P_inf << " Pa\n";
}


// <<< MODIFIED: This entire function is rewritten for C-grid logic >>>
/**
 * @brief Applies boundary conditions for a C-grid around an airfoil.
 * Handles far-field, slip wall, and wake-cut conditions.
 */
void applyAirfoilBoundaryConditions(
    std::vector<std::vector<Primitive>>& V_arr,
    std::vector<std::vector<Conserved>>& U_arr,
    const std::vector<std::vector<double>>& nx_face_j,
    const std::vector<std::vector<double>>& ny_face_j,
    int i_airfoil_start, // Index of the first airfoil cell (e.g., ghost)
    int i_airfoil_end)   // Index *after* the last airfoil cell (e.g., imax + ghost)
{
    const int Ni_total = imax + 2 * ghost;
    const int Nj_total = jmax + 2 * ghost;

    // --- 1. Farfield Boundaries (Applied to Left, Top, and Right edges of computational domain) ---
    const double alpha_rad = alpha_deg * PI / 180.0;
    const double rho_inf = P_inf / (Rgas * T_inf);
    const double a_inf   = std::sqrt(gamma * Rgas * T_inf);
    const double V_inf   = M_inf * a_inf;
    const double u_inf   = V_inf * std::cos(alpha_rad);
    const double v_inf   = V_inf * std::sin(alpha_rad);
    const Primitive V_farfield = {rho_inf, u_inf, v_inf, P_inf};

    // Top boundary (j >= jmax + ghost)
    for (int i = 0; i < Ni_total; ++i) {
        for (int q = 0; q < ghost; ++q) {
            V_arr[i][jmax + ghost + q] = V_farfield;
        }
    }
    // In a C-grid, the left and right boundaries are also far-field.
    // Left boundary (i < ghost)
    for (int j = 0; j < Nj_total; ++j) {
        for (int q = 0; q < ghost; ++q) {
            V_arr[q][j] = V_farfield;
        }
    }
    // Right boundary (i >= imax + ghost)
    for (int j = 0; j < Nj_total; ++j) {
        for (int q = 0; q < ghost; ++q) {
            V_arr[imax + ghost + q][j] = V_farfield;
        }
    }

    // --- 2. C-Grid Bottom Boundary (j < ghost) ---
    // This boundary is a composite of the wake-cut and the airfoil surface.
    const int bottom_int_j = ghost; // First interior j-index

    // 2a. Airfoil Slip Wall
    // Loop over the i-indices that correspond to the airfoil surface.
    for (int i = i_airfoil_start; i < i_airfoil_end; ++i) {
        const Vec n = { nx_face_j[i][ghost], ny_face_j[i][ghost] }; // Normal of the wall face
        for (int q = 1; q <= ghost; ++q) {
            const Primitive& V_interior = V_arr[i][bottom_int_j + (q - 1)];
            Primitive& V_ghost = V_arr[i][bottom_int_j - q];
            const Vec v_int = { V_interior.u, V_interior.v };

            const double un = dot(v_int, n);
            const Vec v_refl = v_int - 2.0 * un * n; // Reflect velocity

            V_ghost.rho = V_interior.rho; // Zero-order extrapolation for density and pressure
            V_ghost.P   = V_interior.P;
            V_ghost.u   = v_refl.x;
            V_ghost.v   = v_refl.y;
        }
    }

    // 2b. Wake Cut
    // The grid wraps around. The ghost cells for i < i_airfoil_start should be filled
    // with data from i >= i_airfoil_end, and vice-versa.
    // This simple implementation averages the states from the cells just above the cut.
    for (int q = 1; q <= ghost; ++q) {
        // Loop up to the start of the airfoil
        for (int i = 0; i < i_airfoil_start; ++i) {
            int i_src = (i_airfoil_end - 1) + (i_airfoil_start - 1 - i); // Corresponding cell on the other side
            if (i_src < Ni_total) {
                const Primitive& V_upper = V_arr[i][bottom_int_j];
                const Primitive& V_lower = V_arr[i_src][bottom_int_j];
                Primitive& V_ghost = V_arr[i][bottom_int_j - q];

                // Average the two interior cells above the cut line
                V_ghost.rho = 0.5 * (V_upper.rho + V_lower.rho);
                V_ghost.u   = 0.5 * (V_upper.u   + V_lower.u);
                V_ghost.v   = 0.5 * (V_upper.v   + V_lower.v);
                V_ghost.P   = 0.5 * (V_upper.P   + V_lower.P);
            }
        }
        // Loop from the end of the airfoil
        for (int i = i_airfoil_end; i < Ni_total; ++i) {
             int i_src = (i_airfoil_start - 1) - (i - i_airfoil_end);
             if (i_src >= 0) {
                const Primitive& V_upper = V_arr[i][bottom_int_j];
                const Primitive& V_lower = V_arr[i_src][bottom_int_j];
                Primitive& V_ghost = V_arr[i][bottom_int_j - q];

                V_ghost.rho = 0.5 * (V_upper.rho + V_lower.rho);
                V_ghost.u   = 0.5 * (V_upper.u   + V_lower.u);
                V_ghost.v   = 0.5 * (V_upper.v   + V_lower.v);
                V_ghost.P   = 0.5 * (V_upper.P   + V_lower.P);
             }
        }
    }

    // --- Finally, update conserved variables U in all ghost cells ---
    auto update_ghost_U = [&](int i, int j) {
        U_arr[i][j] = PrimitiveToConserved(V_arr[i][j]);
    };
    // Left/right belts
    for (int j = 0; j < Nj_total; ++j)
        for (int q = 0; q < ghost; ++q) {
            update_ghost_U(q, j);
            update_ghost_U(Ni_total - 1 - q, j);
        }
    // Bottom/top belts
    for (int i = 0; i < Ni_total; ++i)
        for (int q = 0; q < ghost; ++q) {
            update_ghost_U(i, q);
            update_ghost_U(i, Nj_total - 1 - q);
        }
}


// dt from CFL over interior cells
void compute_local_dt_CFL(double CFLnum,
                      const std::vector<std::vector<double>>& A_face_i,
                      const std::vector<std::vector<double>>& nx_face_i,
                      const std::vector<std::vector<double>>& ny_face_i,
                      const std::vector<std::vector<double>>& A_face_j,
                      const std::vector<std::vector<double>>& nx_face_j,
                      const std::vector<std::vector<double>>& ny_face_j,
                      const std::vector<std::vector<double>>& Vol,
                    std::vector<std::vector<double>>& dt_out)
{
    const int I = imax + 2*ghost;
    const int J = jmax + 2*ghost;
    const double tiny = 1e-14;

    dt_out.assign(I, std::vector<double>(J, 1e-9)); // Initialize with a small value

    for (int j = ghost; j < J - ghost; ++j) {
        for (int i = ghost; i < I - ghost; ++i) {
            const Primitive& W = V[i][j];
            const double a = std::sqrt(gamma * W.P / std::max(W.rho, RHO_MIN));

            // Spectral radius calculation (unchanged)
            double sig = 0.0;
            sig += (std::fabs(W.u * nx_face_i[i][j]   + W.v * ny_face_i[i][j]  ) + a) * A_face_i[i][j];
            sig += (std::fabs(W.u * nx_face_i[i+1][j] + W.v * ny_face_i[i+1][j]) + a) * A_face_i[i+1][j];
            sig += (std::fabs(W.u * nx_face_j[i][j]   + W.v * ny_face_j[i][j]  ) + a) * A_face_j[i][j];
            sig += (std::fabs(W.u * nx_face_j[i][j+1] + W.v * ny_face_j[i][j+1]) + a) * A_face_j[i][j+1];

            const double vol = std::max(Vol[i][j], tiny);
            
            // MODIFIED: Store the local dt in the output array
            dt_out[i][j] = CFLnum * vol / std::max(sig, tiny);
        }
    }
}

// =========================== 2D van Leer flux (with MUSCL) ===========================
//------------------------------------------------------------------------------
// Helper function: safeDenom
// Returns d if |d| >= delta, else returns delta with the same sign as d.
//------------------------------------------------------------------------------
#ifndef VL_DELTA_DEFINED
#define VL_DELTA_DEFINED
static constexpr double VL_DELTA = 1e-12;
#endif

inline double safeDenom(double d, double delta_val = VL_DELTA) {
    return (std::fabs(d) < delta_val) ? ((d >= 0.0) ? delta_val : -delta_val) : d;
}

//------------------------------------------------------------------------------
// Van Leer limiter: ξ(r) = (r + |r|) / (1 + r)
//------------------------------------------------------------------------------
inline double xi(double r) {
    // Using 1.0 + std::fabs(r) in the denominator prevents division by zero.
    return (r + std::fabs(r)) / (1.0 + std::fabs(r));
}


std::function<double(double)> g_limiter_func;

// <<< PASTE THE TWO FUNCTIONS BELOW >>>

// 1. Add the Venkatakrishnan limiter function
inline double venkatakrishnan_limiter(double r) {
    const double k_param = 0.3;
    const double k2 = k_param * k_param;

    if (r <= 0.0) {
        return 0.0;
    }

    const double r2 = r * r;
    return (r2 + 2.0 * r) / (r2 + r + 2.0);
}

// 2. Update select_limiter to include the new option
void select_limiter(int scheme_id) {
    if (scheme_id == 1) {
        std::cout << "[INFO] Using van Leer limiter.\n";
        g_limiter_func = xi;
    } else if (scheme_id == 2) {
        std::cout << "[INFO] Using Venkatakrishnan limiter.\n";
        g_limiter_func = venkatakrishnan_limiter;
    } else {
        std::cout << "[INFO] Limiter disabled (unlimited second-order).\n";
        g_limiter_func = [](double r) { return 1.0; }; 
    }
}

//------------------------------------------------------------------------------
// ******************* FLUX SPLITTING FUNCTIONS (van Leer) *******************
// α/β representation produces the same C± as the classic polynomials.
//------------------------------------------------------------------------------

// Flow direction sensors.
inline double alpha_plus(double M)  { 
    // If M > 0, return 1; if M < 0, return 0.
    if (M > 0.0)
        return 1.0;
    else
        return 0.0;
}

inline double alpha_minus(double M) {
    // If M < 0, return 1; if M > 0, return 0.
    if (M < 0.0)
        return 1.0;
    else
        return 0.0;
}
// Beta sensor: subsonic vs. supersonic.
inline double beta_sensor(double M) {
    // beta = -1 if |M| < 1, and 0 if |M| >= 1.
    if (std::fabs(M) < 1.0)
        return -1.0;
    else
        return 0.0;
}

// C± with α/β form (equivalent to classic van Leer)
inline double Cplus(double M) {
    if (M <= -1.0)
        return 0.0;
    else if (M < 1.0)
        return 0.25 * (M + 1.0) * (M + 1.0);
    else  // M >= 1.0
        return M;                    // subsonic
}
inline double Cminus(double M) {
        if (M <= -1.0)
            return M;
        else if (M < 1.0)
            return -0.25 * (M - 1.0) * (M - 1.0);
        else  // M >= 1.0
            return 0.0;                // subsonic
}

inline double Dplus(double M) {
    if (M <= -1.0)
        return 0.0;
    else if (M < 1.0)
        return (0.25 * (M + 1.0) * (M + 1.0)) * (-M + 2.0);
    else  // M >= 1.0
        return 1.0;
}

inline double Dminus(double M) {
    if (M <= -1.0)
        return 1.0;
    else if (M < 1.0)
        return (-0.25 * (M - 1.0) * (M - 1.0)) * (-M - 2.0);
    else  // M >= 1.0
        return 0.0;
}

//------------------------------------------------------------------------------
// Safety clamp for reconstructed primitives
//------------------------------------------------------------------------------
inline void clamp_primitive(Primitive& W){
    if (W.rho < RHO_MIN) W.rho = RHO_MIN;
    if (W.P   < P_MIN  ) W.P   = P_MIN;
    // (optional) clamp velocities to U/V bounds if desired
}

//------------------------------------------------------------------------------
// ******** First-order van Leer flux in 2D along a face normal (nx, ny) ********
// Uses normal Mach  M = (u·n)/a
// Energy uses 2D total enthalpy: H = γ/(γ-1)*P/ρ + 0.5*(u^2+v^2)
// Pressure split only contributes to momentum along n.
//------------------------------------------------------------------------------
inline Conserved ComputeFaceFluxVanLeerFirstOrderNormal(
    const Primitive& VL, const Primitive& VR,
    double nx, double ny)
{
    // Left
    const double aL  = std::sqrt(gamma * VL.P / VL.rho);
    const double unL = VL.u*nx + VL.v*ny;
    const double ML  = unL / aL;
    const double CpL = Cplus(ML);
    const double DpL = Dplus(ML);
    const double qL2 = VL.u*VL.u + VL.v*VL.v;
    const double HL  = (gamma/(gamma-1.0))*(VL.P/VL.rho) + 0.5*qL2;

    // Right
    const double aR  = std::sqrt(gamma * VR.P / VR.rho);
    const double unR = VR.u*nx + VR.v*ny;
    const double MR  = unR / aR;
    const double CmR = Cminus(MR);
    const double DmR = Dminus(MR);
    const double qR2 = VR.u*VR.u + VR.v*VR.v;
    const double HR  = (gamma/(gamma-1.0))*(VR.P/VR.rho) + 0.5*qR2;

    // Convective mass fluxes (per unit length)
    const double mL  = VL.rho * aL * CpL;
    const double mR  = VR.rho * aR * CmR;

    Conserved F;
    F.rho  = mL + mR;

    const double pSplit = DpL*VL.P + DmR*VR.P;   // only to momentum along n
    F.rhou = mL*VL.u + mR*VR.u + pSplit*nx;
    F.rhov = mL*VL.v + mR*VR.v + pSplit*ny;

    // Energy convective with total enthalpy
    F.E    = mL*HL   + mR*HR;

    return F;
}


//------------------------------------------------------------------------------
// Compute normal fluxes (per unit length) on all faces
// Fi: (imax+1+2g) x (jmax+2g)   (i-faces)
// Fj: (imax+2g)   x (jmax+1+2g) (j-faces)
//------------------------------------------------------------------------------
void compute_fluxes_vl(const std::vector<std::vector<Primitive>>& Varr,
                       const std::vector<std::vector<double>>& nx_face_i,
                       const std::vector<std::vector<double>>& ny_face_i,
                       const std::vector<std::vector<double>>& nx_face_j,
                       const std::vector<std::vector<double>>& ny_face_j,
                       int order, double kappa, bool freezeLimiter,
                       std::vector<std::vector<Conserved>>& Fi,
                       std::vector<std::vector<Conserved>>& Fj)
{
    const int I = imax + 2*ghost;
    const int J = jmax + 2*ghost;

    Fi.assign(I+1, std::vector<Conserved>(J, {0.0,0.0,0.0,0.0}));
    Fj.assign(I,   std::vector<Conserved>(J+1,{0.0,0.0,0.0,0.0}));

    // i-faces: between (i-1,j) and (i,j)
    for (int j = 0; j < J; ++j) {
        for (int i = 1; i <= I-1; ++i) {
            Primitive WL, WR;
            const bool ok2 = (order==2 && i-1-1 >= 0 && i+1 < I); // enough stencil
            if (ok2) muscl_reconstruct_i(Varr, i, j, 2, kappa, freezeLimiter, WL, WR);
            else { WL = Varr[i-1][j]; WR = Varr[i][j]; clamp_primitive(WL); clamp_primitive(WR); }

            const double nx = nx_face_i[i][j], ny = ny_face_i[i][j];
            Fi[i][j] = ComputeFaceFluxVanLeerFirstOrderNormal(WL, WR, nx, ny);
        }
    }

    // j-faces: between (i,j-1) and (i,j)
    for (int j = 1; j <= J-1; ++j) {
        for (int i = 0; i < I; ++i) {
            Primitive WB, WT;
            const bool ok2 = (order==2 && j-1-1 >= 0 && j+1 < J); // enough stencil
            if (ok2) muscl_reconstruct_j(Varr, i, j, 2, kappa, freezeLimiter, WB, WT);
            else { WB = Varr[i][j-1]; WT = Varr[i][j]; clamp_primitive(WB); clamp_primitive(WT); }

            const double nx = nx_face_j[i][j], ny = ny_face_j[i][j];
            Fj[i][j] = ComputeFaceFluxVanLeerFirstOrderNormal(WB, WT, nx, ny);
        }
    }
}

// =========================== 2D Roe flux (with MUSCL) ===========================
//------------------------------------------------------------------------------
// Helper function: safeDenom
//------------------------------------------------------------------------------
#ifndef VL_DELTA_DEFINED
#define VL_DELTA_DEFINED
static constexpr double VL_DELTA = 1e-12;
#endif


// REPLACE with this version
inline void muscl_reconstruct_i(const std::vector<std::vector<Primitive>>& Varr,
                                int i_face, int j,
                                bool use_limiting, double kappa, bool freezeLimiter,
                                Primitive& WL, Primitive& WR)
{
    const int I = (int)Varr.size();
    const int il = i_face - 1;
    const int ir = i_face;
    WL = Varr[il][j]; // Default to 1st order
    WR = Varr[ir][j];

    if (use_limiting && il - 1 >= 0 && ir + 1 < I) {
        auto recon_scalar = [&](auto getter)->std::pair<double,double>{
            const double v_im2 = getter(il - 1, j); // v_i-2
            const double v_im1 = getter(il, j);     // v_i-1 (center of left cell)
            const double v_i   = getter(ir, j);     // v_i   (center of right cell)
            const double v_ip1 = getter(ir + 1, j); // v_i+1

            // Ratio for the left cell (il)
            double r_left = (v_i - v_im1) / safeDenom(v_im1 - v_im2);
            // CORRECTED: Ratio for the right cell (ir)
            double r_right = (v_ip1 - v_i) / safeDenom(v_i - v_im1);

            double psi_left  = g_limiter_func(r_left);
            double psi_right = g_limiter_func(r_right);

            double vL = v_im1 + 0.5 * psi_left  * ( (1-kappa)/2.0 * (v_im1-v_im2) + (1+kappa)/2.0 * (v_i-v_im1) );
            double vR = v_i   - 0.5 * psi_right * ( (1-kappa)/2.0 * (v_ip1-v_i)   + (1+kappa)/2.0 * (v_i-v_im1) );
            return {vL, vR};
        };
        auto gr = [&](int ii,int jj){ return Varr[ii][jj].rho; }; auto gu = [&](int ii,int jj){ return Varr[ii][jj].u; };
        auto gv = [&](int ii,int jj){ return Varr[ii][jj].v; };   auto gP = [&](int ii,int jj){ return Varr[ii][jj].P; };
        auto [rhoL,rhoR] = recon_scalar(gr); auto [uL,uR] = recon_scalar(gu);
        auto [vL,vR] = recon_scalar(gv);     auto [pL,pR] = recon_scalar(gP);
        WL = {rhoL, uL, vL, pL}; WR = {rhoR, uR, vR, pR};
    }
    clamp_primitive(WL); clamp_primitive(WR);
}

// REPLACE with this version
inline void muscl_reconstruct_j(const std::vector<std::vector<Primitive>>& Varr,
                                int i, int j_face,
                                bool use_limiting, double kappa, bool freezeLimiter,
                                Primitive& WB, Primitive& WT)
{
    const int J = (int)Varr[0].size();
    const int jb = j_face - 1;
    const int jt = j_face;
    WB = Varr[i][jb]; // Default to 1st order
    WT = Varr[i][jt];

    if (use_limiting && jb - 1 >= 0 && jt + 1 < J) {
        auto recon_scalar = [&](auto getter)->std::pair<double,double>{
            const double v_jm2 = getter(i, jb - 1); // v_j-2
            const double v_jm1 = getter(i, jb);     // v_j-1 (center of bottom cell)
            const double v_j   = getter(i, jt);     // v_j   (center of top cell)
            const double v_jp1 = getter(i, jt + 1); // v_j+1

            // Ratio for the bottom cell (jb)
            double r_bottom = (v_j - v_jm1) / safeDenom(v_jm1 - v_jm2);
            // CORRECTED: Ratio for the top cell (jt)
            double r_top = (v_jp1 - v_j) / safeDenom(v_j - v_jm1);

            double psi_bottom = g_limiter_func(r_bottom);
            double psi_top    = g_limiter_func(r_top);

            double vB = v_jm1 + 0.5 * psi_bottom * ( (1-kappa)/2.0 * (v_jm1-v_jm2) + (1+kappa)/2.0 * (v_j-v_jm1) );
            double vT = v_j   - 0.5 * psi_top    * ( (1-kappa)/2.0 * (v_jp1-v_j)   + (1+kappa)/2.0 * (v_j-v_jm1) );
            return {vB, vT};
        };
        auto gr = [&](int ii,int jj){ return Varr[ii][jj].rho; }; auto gu = [&](int ii,int jj){ return Varr[ii][jj].u; };
        auto gv = [&](int ii,int jj){ return Varr[ii][jj].v; };   auto gP = [&](int ii,int jj){ return Varr[ii][jj].P; };
        auto [rhoB,rhoT] = recon_scalar(gr); auto [uB,uT] = recon_scalar(gu);
        auto [vB,vT] = recon_scalar(gv);     auto [pB,pT] = recon_scalar(gP);
        WB = {rhoB, uB, vB, pB}; WT = {rhoT, uT, vT, pT};
    }
    clamp_primitive(WB); clamp_primitive(WT);
}
//------------------------------------------------------------------------------
// Roe Flux Implementation
//------------------------------------------------------------------------------
inline void unitize(double& nx, double& ny){
    const double m = std::sqrt(nx*nx + ny*ny);
    if (m > 0.0) { nx /= m; ny /= m; }
}

inline double entropy_fix(double lam, double a_hat, double coef = 0.1){
    const double aeps = std::max(a_hat, 1e-12);
    const double eps  = coef * aeps;
    const double ab   = std::fabs(lam);
    if (ab >= 2.0*eps) return ab;
    return 0.25*(lam*lam)/eps + eps;
}

inline void ComputeWaveStrengthsRoeNormal(
    const Primitive& VL, const Primitive& VR,
    double nx, double ny, double gamma,
    double& rho_hat, double& uhat_n, double& uhat_t, double& h_hat, double& a_hat,
    double& a1, double& ac, double& at, double& a3,
    double& l1, double& lc, double& lt, double& l3)
{
    const double tx = -ny, ty = nx;

    auto proj = [&](const Primitive& W, double& un, double& ut){
        un = W.u*nx + W.v*ny;
        ut = W.u*tx + W.v*ty;
    };
    double unL, utL, unR, utR;
    proj(VL, unL, utL); proj(VR, unR, utR);

    const double rL = std::max(VL.rho, RHO_MIN);
    const double rR = std::max(VR.rho, RHO_MIN);
    const double sL = std::sqrt(rL), sR = std::sqrt(rR);
    const double sS = sL + sR;
    const double inv_sS = (sS > 0.0) ? 1.0/sS : 0.0;

    uhat_n = (sL*unL + sR*unR) * inv_sS;
    uhat_t = (sL*utL + sR*utR) * inv_sS;

    const double qL2 = VL.u*VL.u + VL.v*VL.v;
    const double qR2 = VR.u*VR.u + VR.v*VR.v;

    const double hL = (gamma/(gamma-1.0))*(VL.P/rL) + 0.5*qL2;
    const double hR = (gamma/(gamma-1.0))*(VR.P/rR) + 0.5*qR2;
    h_hat = (sL*hL + sR*hR) * inv_sS;

    a_hat  = std::sqrt(std::max((gamma-1.0)*(h_hat - 0.5*(uhat_n*uhat_n + uhat_t*uhat_t)), 1e-16));
    rho_hat = std::sqrt(rL*rR);

    const double d_r  = rR - rL;
    const double d_p  = VR.P - VL.P;
    const double d_un = unR - unL;
    const double d_ut = utR - utL;

    const double inv_a2 = 1.0/(a_hat*a_hat);
    const double aco    = rho_hat * a_hat;

    a1 = 0.5*( d_p - aco*d_un ) * inv_a2;
    ac = d_r - d_p*inv_a2;
    at = rho_hat * d_ut;
    a3 = 0.5*( d_p + aco*d_un ) * inv_a2;

    l1 = entropy_fix(uhat_n - a_hat, a_hat);
    lc = entropy_fix(uhat_n,         a_hat);
    lt = entropy_fix(uhat_n,         a_hat);
    l3 = entropy_fix(uhat_n + a_hat, a_hat);
}

inline Conserved RoeFluxNormal(const Primitive& WL, const Primitive& WR,
                               double nx, double ny, double gamma)
{
    double rhoh, un_hat, ut_hat, hh, ah;
    double a1, ac, at, a3;
    double l1, lc, lt, l3;
    ComputeWaveStrengthsRoeNormal(WL, WR, nx, ny, gamma,
                                  rhoh, un_hat, ut_hat, hh, ah,
                                  a1, ac, at, a3,
                                  l1, lc, lt, l3);

    const double tx = -ny, ty = nx;

    auto flux_hat = [&](const Primitive& W){
        const double un = W.u*nx + W.v*ny;
        const double q2 = W.u*W.u + W.v*W.v;
        const double E  = W.P/(gamma-1.0) + 0.5*W.rho*q2;

        Conserved Fh;
        Fh.rho  = W.rho*un;
        Fh.rhou = W.rho*un*W.u + W.P*nx;
        Fh.rhov = W.rho*un*W.v + W.P*ny;
        Fh.E    = (E + W.P)*un;
        return Fh;
    };

    Conserved FL = flux_hat(WL), FR = flux_hat(WR);

    auto add_scaled_wave = [](Conserved& D, double s,
                              double r1, double r2, double r3, double r4) {
        D.rho  += s * r1;
        D.rhou += s * r2;
        D.rhov += s * r3;
        D.E    += s * r4;
    };

    Conserved D_xy{0,0,0,0};
    const double u_hat_x = un_hat*nx + ut_hat*tx;
    const double u_hat_y = un_hat*ny + ut_hat*ty;
    const double q2_hat = u_hat_x*u_hat_x + u_hat_y*u_hat_y;
    
    add_scaled_wave(D_xy, l1*a1, 1.0, u_hat_x - ah*nx, u_hat_y - ah*ny, hh - un_hat*ah);
    add_scaled_wave(D_xy, lc*ac, 1.0, u_hat_x, u_hat_y, 0.5*q2_hat);
    add_scaled_wave(D_xy, lt*at, 0.0, tx, ty, ut_hat);
    add_scaled_wave(D_xy, l3*a3, 1.0, u_hat_x + ah*nx, u_hat_y + ah*ny, hh + un_hat*ah);

    return 0.5 * (FL + FR) - 0.5 * D_xy;
}

void compute_fluxes_roe(const std::vector<std::vector<Primitive>>& Varr,
                        const std::vector<std::vector<double>>& nx_face_i,
                        const std::vector<std::vector<double>>& ny_face_i,
                        const std::vector<std::vector<double>>& nx_face_j,
                        const std::vector<std::vector<double>>& ny_face_j,
                        int order, double kappa, bool freezeLimiter,
                        std::vector<std::vector<Conserved>>& Fi,
                        std::vector<std::vector<Conserved>>& Fj)
{
    const int I = imax + 2*ghost;
    const int J = jmax + 2*ghost;

    Fi.assign(I+1, std::vector<Conserved>(J, {0.0,0.0,0.0,0.0}));
    Fj.assign(I,   std::vector<Conserved>(J+1,{0.0,0.0,0.0,0.0}));

    // i-faces
    // In compute_fluxes_roe
    for (int j = 0; j < J; ++j){
        for (int i = 1; i < I; ++i){ 
            Primitive WL, WR;
            // FIX: Pass (order == 2) to the boolean parameter
            muscl_reconstruct_i(Varr, i, j, (order == 2), kappa, freezeLimiter, WL, WR);
            double nx = nx_face_i[i][j], ny = ny_face_i[i][j];
            Fi[i][j] = RoeFluxNormal(WL, WR, nx, ny, gamma);
        }
    }

// j-faces
    for (int j = 1; j < J; ++j){
        for (int i = 0; i < I; ++i){
            Primitive WB, WT;
            // FIX: Pass (order == 2) to the boolean parameter
            muscl_reconstruct_j(Varr, i, j, (order == 2), kappa, freezeLimiter, WB, WT);
            double nx = nx_face_j[i][j], ny = ny_face_j[i][j];
            Fj[i][j] = RoeFluxNormal(WB, WT, nx, ny, gamma);
        }
    }
}


void add_flux_divergence_to_R_cellloop(
    const std::vector<std::vector<Conserved>>& Fi,
    const std::vector<std::vector<Conserved>>& Fj,
    const std::vector<std::vector<double>>& A_face_i,
    const std::vector<std::vector<double>>& A_face_j,
    std::vector<std::vector<Conserved>>& R)
{
    const int I = imax + 2*ghost, J = jmax + 2*ghost;
    R.assign(I, std::vector<Conserved>(J, {0,0,0,0}));

    for (int j = ghost; j < J - ghost; ++j){
        for (int i = ghost; i < I - ghost; ++i){
            Conserved flux_balance = {0,0,0,0};
            flux_balance += A_face_i[i+1][j] * Fi[i+1][j]; // Right face
            flux_balance -= A_face_i[i  ][j] * Fi[i  ][j]; // Left face
            flux_balance += A_face_j[i][j+1] * Fj[i][j+1]; // Top face
            flux_balance -= A_face_j[i][j  ] * Fj[i][j  ]; // Bottom face
            R[i][j] = flux_balance;
        }
    }
}

// REPLACE your existing buildAirfoilRHS function
void buildAirfoilRHS(
    const std::vector<std::vector<double>>& A_face_i,
    const std::vector<std::vector<double>>& nx_face_i,
    const std::vector<std::vector<double>>& ny_face_i,
    const std::vector<std::vector<double>>& A_face_j,
    const std::vector<std::vector<double>>& nx_face_j,
    const std::vector<std::vector<double>>& ny_face_j,
    const std::vector<std::vector<double>>& Vol,
    bool use_limiting, // NEW: controls 1st/2nd order
    double kappa, bool freezeLimiter,
    std::vector<std::vector<Conserved>>& G, // Output: G = R/Vol
    int i_airfoil_start, int i_airfoil_end)
{
    const int I = imax + 2*ghost, J = jmax + 2*ghost;

    applyAirfoilBoundaryConditions(V, U, nx_face_j, ny_face_j, i_airfoil_start, i_airfoil_end);

    std::vector<std::vector<Conserved>> Fi, Fj;
    compute_fluxes_roe(V, nx_face_i, ny_face_i, nx_face_j, ny_face_j, 
                       use_limiting ? 2 : 1, // Pass order based on flag
                       kappa, freezeLimiter, Fi, Fj);

    std::vector<std::vector<Conserved>> R;
    add_flux_divergence_to_R_cellloop(Fi, Fj, A_face_i, A_face_j, R);

    G.assign(I, std::vector<Conserved>(J, {0,0,0,0}));
    for (int j = ghost; j < J - ghost; ++j) {
        for (int i = ghost; i < I - ghost; ++i) {
            G[i][j] = R[i][j] / Vol[i][j];
        }
    }
}

// REPLACE your existing rk4_step_airfoil function
void rk4_step_airfoil(
                      const std::vector<std::vector<double>>& dt_array,
                      const std::vector<std::vector<double>>& A_face_i,
                      const std::vector<std::vector<double>>& nx_face_i,
                      const std::vector<std::vector<double>>& ny_face_i,
                      const std::vector<std::vector<double>>& A_face_j,
                      const std::vector<std::vector<double>>& nx_face_j,
                      const std::vector<std::vector<double>>& ny_face_j,
                      const std::vector<std::vector<double>>& Vol,
                      bool use_limiting, // NEW: controls 1st/2nd order
                      double kappa, bool freezeLimiter,
                      int i_airfoil_start, int i_airfoil_end)
{
    const int I = imax + 2*ghost, J = jmax + 2*ghost;
    auto U0 = U;
    std::vector<std::vector<Conserved>> k1, k2, k3, k4;

    // --- Stage 1 ---
    buildAirfoilRHS(A_face_i, nx_face_i, ny_face_i, A_face_j, nx_face_j, ny_face_j, Vol, use_limiting, kappa, freezeLimiter, k1, i_airfoil_start, i_airfoil_end);

    // --- Stage 2 ---
    U = U0;
    for (int j=ghost; j<J-ghost; ++j) for (int i=ghost; i<I-ghost; ++i) U[i][j] -= 0.5 * dt_array[i][j] * k1[i][j];
    GlobalConservedToPrimitive();
    buildAirfoilRHS(A_face_i, nx_face_i, ny_face_i, A_face_j, nx_face_j, ny_face_j, Vol, use_limiting, kappa, freezeLimiter, k2, i_airfoil_start, i_airfoil_end);

    // --- Stage 3 ---
    U = U0;
    for (int j=ghost; j<J-ghost; ++j) for (int i=ghost; i<I-ghost; ++i) U[i][j] -= 0.5 * dt_array[i][j] * k2[i][j];
    GlobalConservedToPrimitive();
    buildAirfoilRHS(A_face_i, nx_face_i, ny_face_i, A_face_j, nx_face_j, ny_face_j, Vol, use_limiting, kappa, freezeLimiter, k3, i_airfoil_start, i_airfoil_end);

    // --- Stage 4 ---
    U = U0;
    for (int j=ghost; j<J-ghost; ++j) for (int i=ghost; i<I-ghost; ++i) U[i][j] -= dt_array[i][j] * k3[i][j];
    GlobalConservedToPrimitive();
    buildAirfoilRHS(A_face_i, nx_face_i, ny_face_i, A_face_j, nx_face_j, ny_face_j, Vol, use_limiting, kappa, freezeLimiter, k4, i_airfoil_start, i_airfoil_end);

    // --- Final Combination ---
    U = U0;
    for (int j=ghost; j<J-ghost; ++j)
        for (int i=ghost; i<I-ghost; ++i) {
            Conserved k_sum = k1[i][j] + 2.0*k2[i][j] + 2.0*k3[i][j] + k4[i][j];
            U[i][j] -= (dt_array[i][j] / 6.0) * k_sum;
        }
    GlobalConservedToPrimitive();
}


// compute RMS (L2) and Linf per component over INTERIOR cells only
struct CompNorms {
    double l2_cont=0, l2_momx=0, l2_momy=0, l2_energy=0;
    double linf_cont=0, linf_momx=0, linf_momy=0, linf_energy=0;
};

inline CompNorms compute_component_norms(const std::vector<std::vector<Conserved>>& A)
{
    const int I = imax + 2*ghost, J = jmax + 2*ghost;
    double s1=0, s2=0, s3=0, s4=0; // sum of squares
    double m1=0, m2=0, m3=0, m4=0; // max abs
    std::size_t N = 0;

    for (int j=ghost; j<J-ghost; ++j){
        for (int i=ghost; i<I-ghost; ++i){
            const auto& a = A[i][j];
            s1 += a.rho  * a.rho;   m1 = std::max(m1, std::fabs(a.rho ));
            s2 += a.rhou * a.rhou;  m2 = std::max(m2, std::fabs(a.rhou));
            s3 += a.rhov * a.rhov;  m3 = std::max(m3, std::fabs(a.rhov));
            s4 += a.E    * a.E;     m4 = std::max(m4, std::fabs(a.E   ));
            ++N;
        }
    }
    const double invN = (N>0)? 1.0/double(N) : 0.0;

    CompNorms n;
    n.l2_cont   = std::sqrt(s1*invN);
    n.l2_momx   = std::sqrt(s2*invN);
    n.l2_momy   = std::sqrt(s3*invN);
    n.l2_energy = std::sqrt(s4*invN);
    n.linf_cont   = m1;
    n.linf_momx   = m2;
    n.linf_momy   = m3;
    n.linf_energy = m4;
    return n;
}

// pretty printer: relative L2 only + combined (max across equations).
// Call with reset_base=true on first call (or after a restart) to set the baseline.
inline void print_residuals(const std::vector<std::vector<Conserved>>& G,
                            int iter, bool reset_base=false,
                            const char* tag="RHS")
{
    static bool have_base = false;
    static CompNorms base;

    const CompNorms cur = compute_component_norms(G);

    if (reset_base || !have_base) {
        base = cur;
        have_base = true;
    }

    auto rel = [](double v, double b){
        const double tiny = 1e-300;                 // robust against zeros
        return v / std::max(std::abs(b), tiny);
    };

    // Relative (normalized) L2 residuals
    const double r_cont   = rel(cur.l2_cont,   base.l2_cont);
    const double r_momx   = rel(cur.l2_momx,   base.l2_momx);
    const double r_momy   = rel(cur.l2_momy,   base.l2_momy);
    const double r_energy = rel(cur.l2_energy, base.l2_energy);

    // Combined residual = worst across equations
    const double combined = std::max({r_cont, r_momx, r_momy, r_energy});

    std::cout << std::scientific << std::setprecision(6);
    std::cout << "[IT " << std::setw(6) << iter << "] " << tag
              << "  Rel(L2): "
              << "cont="   << r_cont
              << "  momx=" << r_momx
              << "  momy=" << r_momy
              << "  energy=" << r_energy
              << "   |  Combined=" << combined
              << "\n";
}



// Writes a Tecplot BLOCK zone. If writeGhosts=true, it writes the padded grid
// (nodes with ghosts) + all cell-centered fields including ghosts.
// Adds a cell-centered "ghost" mask: 1 in ghost belt, 0 in physical interior.
void OutputSolution2D(const std::string &filename, int iter, bool writeGhosts=false)
{
    std::ofstream f(filename, std::ios::app);
    if (!f) { std::cerr << "Error: cannot open " << filename << "\n"; return; }

    auto safe = [](double v){ return std::isfinite(v) ? v : -999.9; };
    auto pos  = [](double v, double lo){ return (std::isfinite(v) && v>lo)? v : lo; };

    const int g = ghost;

    // --- Build nodal arrays to write ---
    // <<< THIS BLOCK IS THE CORRECTED LOGIC >>>
    // It now correctly chooses between the ghosted and interior-only global grid variables.
    std::vector<std::vector<double>> Xw, Yw;
    if (writeGhosts) {
        Xw = x_node; // Use the global grid that has ghosts
        Yw = y_node;
    } else {
        Xw = x_node_interior; // Use the global grid with only interior nodes
        Yw = y_node_interior;
    }
    // <<< END OF CORRECTION >>>

    const int I_nodes = (int)Xw.size();
    const int J_nodes = I_nodes ? (int)Xw[0].size() : 0;
    const int I_cells = I_nodes - 1;       // Tecplot structured rule
    const int J_cells = J_nodes - 1;

    // --- Header (BLOCK, X/Y nodal, rest cell-centered) ---
    if (iter == 0) {
        f << "TITLE = \"2D Supersonic Inlet Solution\"\n"; // Updated title
        // Note: include a ghost mask var at the end
        f << "VARIABLES = \"X\" \"Y\" \"rho\" \"u\" \"v\" \"P\" \"Mach\" \"ghost\"\n";
    }
    f << "ZONE T=\"iter=" << iter << (writeGhosts ? "_ghosts" : "_phys")
      << "\", STRANDID=1, SOLUTIONTIME=" << iter
      << ", I=" << I_nodes << " J=" << J_nodes
      << ", DATAPACKING=BLOCK\n"
      << "VARLOCATION=([3-8]=CELLCENTERED)\n";

    // --- Blocks: X (nodal), then Y (nodal) ---
    for (int j=0; j<J_nodes; ++j)
        for (int i=0; i<I_nodes; ++i)
            f << safe(Xw[i][j]) << "\n";

    for (int j=0; j<J_nodes; ++j)
        for (int i=0; i<I_nodes; ++i)
            f << safe(Yw[i][j]) << "\n";

    // --- Cell-centered blocks: rho, u, v, P, Mach, ghost ---
    // When NOT writing ghosts, take values from interior slice V[i+g][j+g].
    // When writing ghosts, dump the whole padded V as-is.
    for (int j=0; j<J_cells; ++j)
        for (int i=0; i<I_cells; ++i) {
            const Primitive &W = writeGhosts ? V[i][j] : V[i+g][j+g];
            f << safe(W.rho) << "\n";
        }

    for (int j=0; j<J_cells; ++j)
        for (int i=0; i<I_cells; ++i) {
            const Primitive &W = writeGhosts ? V[i][j] : V[i+g][j+g];
            f << safe(W.u) << "\n";
        }

    for (int j=0; j<J_cells; ++j)
        for (int i=0; i<I_cells; ++i) {
            const Primitive &W = writeGhosts ? V[i][j] : V[i+g][j+g];
            f << safe(W.v) << "\n";
        }

    for (int j=0; j<J_cells; ++j)
        for (int i=0; i<I_cells; ++i) {
            const Primitive &W = writeGhosts ? V[i][j] : V[i+g][j+g];
            f << safe(W.P) << "\n";
        }

    for (int j=0; j<J_cells; ++j)
        for (int i=0; i<I_cells; ++i) {
            const Primitive &W = writeGhosts ? V[i][j] : V[i+g][j+g];
            double rho = pos(W.rho, RHO_MIN), P = pos(W.P, P_MIN);
            double a   = std::sqrt(gamma * P / rho);
            double q   = std::sqrt(W.u*W.u + W.v*W.v);
            f << safe(q / (a > 0 ? a : 1e-12)) << "\n";
        }

    // ghost mask (cell-centered): 1 = ghost, 0 = interior
    for (int j=0; j<J_cells; ++j)
        for (int i=0; i<I_cells; ++i) {
            int gi = i, gj = j; // indices into padded arrays when writeGhosts=true
            if (!writeGhosts) { gi = i + g; gj = j + g; }
            const int I0 = g, I1 = g + imax - 1;
            const int J0 = g, J1 = g + jmax - 1;
            const int isGhost = (gi < I0 || gi > I1 || gj < J0 || gj > J1) ? 1 : 0;
            f << isGhost << "\n";
        }

    f.close();
    std::cout << "[INFO] Wrote Tecplot zone iter=" << iter
              << (writeGhosts? " (with ghosts)" : " (physical only)") << "\n";
}

// ADD THIS ENTIRE NEW FUNCTION

/**
 * @brief Writes the relative L2 residuals for each component to a CSV file.
 *
 * This function mirrors the calculations in print_residuals but writes the output
 * to a file for easy plotting and analysis.
 *
 * @param filename The name of the output CSV file.
 * @param G The residual array (R/Vol).
 * @param iter The current iteration number.
 * @param reset_base If true, sets the current residual as the baseline for normalization.
 */
void write_residuals_to_file(
    const std::string& filename,
    const std::vector<std::vector<Conserved>>& G,
    int iter,
    bool reset_base = false)
{
    // These static variables mirror the logic in print_residuals to ensure consistency
    static bool have_base_file = false;
    static CompNorms base_file;

    const CompNorms cur = compute_component_norms(G);

    if (reset_base || !have_base_file) {
        base_file = cur;
        have_base_file = true;
    }

    auto rel = [](double v, double b){
        const double tiny = 1e-300;
        return v / std::max(std::abs(b), tiny);
    };

    // Calculate the same relative (normalized) L2 residuals
    const double r_cont   = rel(cur.l2_cont,   base_file.l2_cont);
    const double r_momx   = rel(cur.l2_momx,   base_file.l2_momx);
    const double r_momy   = rel(cur.l2_momy,   base_file.l2_momy);
    const double r_energy = rel(cur.l2_energy, base_file.l2_energy);

    // Open file in append mode. The file is created if it doesn't exist.
    std::ofstream f(filename, std::ios::app);
    if (!f) {
        std::cerr << "[ERROR] Cannot open residual history file: " << filename << "\n";
        return;
    }

    // If this is the first write (iter 0), add the CSV header line.
    if (iter == 0 && reset_base) {
        f << "Iteration,Continuity,X-Momentum,Y-Momentum,Energy\n";
    }

    // Write the data for the current iteration
    f << iter << ","
      << std::scientific << std::setprecision(8)
      << r_cont << ","
      << r_momx << ","
      << r_momy << ","
      << r_energy << "\n";

    f.close();
}

/**
 * @brief Calculates lift/drag coefficients and writes Cp distribution to a file.
 */
void calculateAndWriteAeroData(
    const std::string& cp_filename,
    const std::vector<std::vector<Primitive>>& V_in,
    const std::vector<std::vector<double>>& A_face_j,
    const std::vector<std::vector<double>>& nx_face_j,
    const std::vector<std::vector<double>>& ny_face_j,
    const std::vector<std::vector<double>>& x_node_int,
    int i_airfoil_start,
    int i_airfoil_end)
{
    // 1. Calculate freestream dynamic pressure
    const double rho_inf = P_inf / (Rgas * T_inf);
    const double a_inf   = std::sqrt(gamma * Rgas * T_inf);
    const double V_inf   = M_inf * a_inf;
    const double q_inf   = 0.5 * rho_inf * V_inf * V_inf;
    const double alpha_rad = alpha_deg * PI / 180.0;

    // 2. Find chord length and the index of the leading edge node
    double x_le = std::numeric_limits<double>::max();
    double x_te = std::numeric_limits<double>::lowest();
    int i_le_index = -1; // Index of the leading edge node in the ghosted array convention

    // Airfoil surface corresponds to j=0 boundary of the interior node grid.
    // The physical airfoil cells are i_airfoil_start to i_airfoil_end-1 in the ghosted array.
    // Their corresponding nodes are i_airfoil_start-ghost to i_airfoil_end-ghost in the interior grid.
    for (int i = i_airfoil_start - ghost; i <= i_airfoil_end - ghost; ++i) {
        double current_x = x_node_int[i][0];
        if (current_x < x_le) {
            x_le = current_x;
            i_le_index = i + ghost; // Store the index in the ghosted array convention
        }
        if (current_x > x_te) x_te = current_x;
    }
    double chord = x_te - x_le;
    if (i_le_index == -1) {
        std::cerr << "[ERROR] Could not determine leading edge.\n";
        return;
    }

    // 3. Integrate pressure forces over the airfoil surface for Cd/Cl
    double Fx_total = 0.0;
    double Fy_total = 0.0;

    for (int i = i_airfoil_start; i < i_airfoil_end; ++i) {
        const double P_surf = V_in[i][ghost].P;
        const double Af = A_face_j[i][ghost];
        const double nx = nx_face_j[i][ghost];
        const double ny = ny_face_j[i][ghost];
        Fx_total -= P_surf * nx * Af;
        Fy_total -= P_surf * ny * Af;
    }
    
    // 4. Rotate forces and non-dimensionalize
    const double Drag =  Fx_total * std::cos(alpha_rad) + Fy_total * std::sin(alpha_rad);
    const double Lift = -Fx_total * std::sin(alpha_rad) + Fy_total * std::cos(alpha_rad);
    const double Cd = Drag / (q_inf * (chord + 1e-12));
    const double Cl = Lift / (q_inf * (chord + 1e-12));

    std::cout << "       Cd=" << std::fixed << std::setprecision(6) << Cd
              << ", Cl=" << Cl << "\n";

    // 5. ---- Write Cp distribution to file ----
    std::ofstream f(cp_filename);
    if (!f) {
        std::cerr << "[ERROR] Could not open " << cp_filename << " for writing.\n";
        return;
    }
    f << "x/c,Cp,Surface\n"; // CSV Header

    // Write upper surface data (from LE to TE)
    // The upper surface corresponds to increasing i index from the LE
    for (int i = i_le_index; i < i_airfoil_end; ++i) {
        const double P_surf = V_in[i][ghost].P;
        const double Cp = (P_surf - P_inf) / q_inf;
        const double x_coord = 0.5 * (x_node_int[i-ghost][0] + x_node_int[i-ghost+1][0]);
        const double x_c = (x_coord - x_le) / (chord + 1e-12);
        f << x_c << "," << Cp << ",Upper\n";
    }

    // Write lower surface data (from LE to TE, which means decreasing index from LE)
    for (int i = i_le_index; i >= i_airfoil_start; --i) {
        const double P_surf = V_in[i][ghost].P;
        const double Cp = (P_surf - P_inf) / q_inf;
        const double x_coord = 0.5 * (x_node_int[i-ghost][0] + x_node_int[i-ghost+1][0]);
        const double x_c = (x_coord - x_le) / (chord + 1e-12);
        f << x_c << "," << Cp << ",Lower\n";
    }
    f.close();
}

int main() {
    // --------------- run controls ---------------
    const double kappa = -1.0; 
    const int limiter_scheme = 2; // 1: van Leer, 2: Venkatakrishnan
    select_limiter(limiter_scheme);

    bool freezeLimiter = false;
    const int maxIter = 50000;
    const int writeEvery = 2000;
    const int residual_out_freq = 50;
    
    // --- Strategy for transitioning from 1st to 2nd order ---
    const int order_switch_iter = 5000;

    // --------------- output file ---------------
    std::string outFolder = "Output_Airfoil";
    if (!fs::exists(outFolder)) fs::create_directory(outFolder);
    const std::string solFile = outFolder + "/Airfoil_Solution.dat";
    { std::ofstream(solFile, std::ios::out).close(); }
    const std::string residualFile = outFolder + "/residual_history.csv";
    { std::ofstream(residualFile, std::ios::out).close(); }

    // --------------- mesh / geometry ---------------
    const std::string meshFile = R"(C:\Users\monicashanmugam\OneDrive - Virginia Tech\Desktop\Virginia Tech\CFD\Projectv2\Project_Files\Project_Files\Grids\NACA64A006-Grids\NACA64A006.fine.385x105.grd)";

    std::vector<std::vector<double>>
        x_cell, y_cell, A_face_i, A_face_j, nx_face_i, ny_face_i,
        nx_face_j, ny_face_j, cellVolume;
    double xmin=0, xmax=0, ymin=0, ymax=0, dx=0, dy=0;

    readCurviMeshFromFile(meshFile, x_cell, y_cell, A_face_i, A_face_j,
                          nx_face_i, ny_face_i, nx_face_j, ny_face_j, cellVolume,
                          xmin, xmax, ymin, ymax, dx, dy);
    std::cout << "[INFO] Airfoil mesh loaded: imax="<<imax<<" jmax="<<jmax<<"\n";
    
    // Approximate indices for the start and end of the airfoil on the bottom boundary
    int i_le_approx = imax / 4; 
    int i_te_approx = imax - i_le_approx; 
    int i_airfoil_start = ghost + i_le_approx;
    int i_airfoil_end   = ghost + i_te_approx;
    std::cout << "[INFO] Airfoil surface is assumed from i=" << i_airfoil_start
              << " to i=" << i_airfoil_end << " on the bottom boundary.\n";
    
    // --------------- init ---------------
    initializeAirfoilFlow();

    // --------------- baseline RHS + write initial zones ---------------
    std::vector<std::vector<Conserved>> G0;
    buildAirfoilRHS(A_face_i, nx_face_i, ny_face_i, A_face_j, nx_face_j, ny_face_j,
                    cellVolume, false, kappa, freezeLimiter, G0, i_airfoil_start, i_airfoil_end);
    print_residuals(G0, 0, true, "RHS");
    write_residuals_to_file(residualFile, G0, 0, true);
    OutputSolution2D(solFile, 0, false);

    std::vector<std::vector<double>> dt_array;
    
    // --------------- time loop ---------------
    const double final_CFL = 0.5; // A more conservative CFL for transonic flow
    const int ramp_iterations = 4000;
    bool use_limiting = false; // Start in 1st order mode

    for (int iter = 1; iter <= maxIter; ++iter) {
        // 1. RAMP THE CFL
        double current_CFL = final_CFL;
        if (iter < ramp_iterations) {
            current_CFL = 0.1 + (final_CFL - 0.1) * (double(iter) / ramp_iterations);
        }

        // 2. SWITCH TO 2ND ORDER
        if (iter >= order_switch_iter && !use_limiting) {
            std::cout << "\n[INFO] Switching to second-order scheme at iteration " << iter << "\n";
            use_limiting = true;
        }

        // --- Execute a time step ---
        compute_local_dt_CFL(current_CFL, A_face_i, nx_face_i, ny_face_i, A_face_j, nx_face_j, ny_face_j, cellVolume, dt_array);

        rk4_step_airfoil(dt_array, A_face_i, nx_face_i, ny_face_i, A_face_j, nx_face_j, ny_face_j,
                         cellVolume, use_limiting, kappa, freezeLimiter, i_airfoil_start, i_airfoil_end);

        // --- Output and monitoring ---
        if (iter % residual_out_freq == 0 || iter == maxIter) {
            std::vector<std::vector<Conserved>> Gnow;
            buildAirfoilRHS(A_face_i, nx_face_i, ny_face_i, A_face_j, nx_face_j, ny_face_j,
                            cellVolume, use_limiting, kappa, freezeLimiter, Gnow, i_airfoil_start, i_airfoil_end);
            print_residuals(Gnow, iter, false, "RHS");
            write_residuals_to_file(residualFile, Gnow, iter, false);
            calculateAndWriteAeroData(outFolder + "/cp_temp.csv", V, A_face_j, nx_face_j, ny_face_j, x_node_interior, i_airfoil_start, i_airfoil_end);
        }

        if (iter % writeEvery == 0 || iter == maxIter) {
            OutputSolution2D(solFile, iter, false);
        }
    }
    
    // --- Final Data Output ---
    std::cout << "[INFO] Writing final pressure coefficient distribution...\n";
    calculateAndWriteAeroData(outFolder + "/cp_distribution.csv", V, A_face_j, nx_face_j, ny_face_j, x_node_interior, i_airfoil_start, i_airfoil_end);

    std::cout << "[DONE]\n";
    return 0;
}