#pragma once

// Fixtures shared by the tests of the VLE and VLLE routines. They have internal linkage, as FLUIDDATAPATH has.
// A test file includes test_common.in, which defines FLUIDDATAPATH, before this header

#include <string>
#include <tuple>
#include <vector>

#include <Eigen/Dense>

#include "teqp/cpp/teqpcpp.hpp"
#include "teqp/models/multifluid.hpp"
#include "teqp/models/multifluid_ancillaries.hpp"

namespace {

// Nitrogen + ethane, as in the examples in https://doi.org/10.1021/acs.iecr.1c04703
const std::vector<std::string> nitrogen_ethane = {"Nitrogen", "Ethane"};

// The pressure of the isobars of nitrogen + ethane in the tests
const double p_isobar = 29.0e5; // [Pa] # From Antolovic

// The vapor and the two liquids of nitrogen + ethane in equilibrium at p_isobar, as found by find_VLLE_p_binary from the
// isobars (rounded; the tests polish them)
struct VLLEState { double p, T; Eigen::ArrayXd rhovecV, rhovecL1, rhovecL2; };
const VLLEState nitrogen_ethane_29bar{
    p_isobar, 125.1439,
    (Eigen::ArrayXd(2) << 4920.94, 9.668).finished(),
    (Eigen::ArrayXd(2) << 6008.43, 15630.57).finished(),
    (Eigen::ArrayXd(2) << 18949.10, 1540.76).finished()
};

// The tolerances (absolute and relative, on the residuals and on the step) of the VLLE polishers in the tests
const double polish_tol = 1e-10;

inline auto ancillaries(const std::string& fluid){
    auto m0 = teqp::build_multifluid_model({fluid}, FLUIDDATAPATH);
    return teqp::MultiFluidVLEAncillaries(nlohmann::json::parse(m0.get_meta()).at("pures")[0].at("ANCILLARIES"));
}

// Saturated liquid and vapor of a pure fluid at T, as molar concentrations of a binary mixture in which the fluid has
// the index ipure: the ancillary densities polished by pure_VLE_T
inline auto pure_saturation_T(const std::string& fluid, int ipure, double T){
    auto pure = teqp::cppinterface::make_multifluid_model({fluid}, FLUIDDATAPATH);
    auto anc = ancillaries(fluid);
    auto rhoLrhoV = pure->pure_VLE_T(T, anc.rhoL(T), anc.rhoV(T), 10);
    Eigen::ArrayXd rhovecL = Eigen::ArrayXd::Zero(2), rhovecV = Eigen::ArrayXd::Zero(2);
    rhovecL[ipure] = rhoLrhoV[0];
    rhovecV[ipure] = rhoLrhoV[1];
    return std::make_tuple(rhovecL, rhovecV);
}

// Saturation temperature, liquid and vapor of a pure fluid at p: T from the ancillary pressure by five Newton
// steps, the densities as in pure_saturation_T
inline auto pure_saturation_p(const std::string& fluid, int ipure, double p){
    auto pure = teqp::cppinterface::make_multifluid_model({fluid}, FLUIDDATAPATH);
    auto anc = ancillaries(fluid);
    double T0 = anc.pV.T_r*0.9;
    for (auto counter = 0; counter < 5; ++counter){
        auto r = anc.pL(T0) - p;
        auto drdT = pure->dpsatdT_pure(T0, anc.rhoL(T0), anc.rhoV(T0));
        T0 -= r/drdT;
    }
    auto [rhovecL, rhovecV] = pure_saturation_T(fluid, ipure, T0);
    return std::make_tuple(T0, rhovecL, rhovecV);
}

}
