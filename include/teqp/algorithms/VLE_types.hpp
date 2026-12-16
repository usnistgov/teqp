#pragma once

#include "nlohmann/json.hpp"

namespace teqp{

struct TVLEOptions {
    double init_dt = 1e-5, abs_err = 1e-8, rel_err = 1e-8, max_dt = 100000, init_c = 1.0, p_termination = 1e15, crit_termination = 1e-12;
    int max_steps = 1000, integration_order = 5, revision = 1, verbosity = 0;
    bool polish = true, polish_exception_on_fail = false;
    double polish_reltol_rho = 0.05;
    bool calc_criticality = false;
    bool terminate_unstable = false;
};

struct PVLEOptions {
    double init_dt = 1e-5, abs_err = 1e-8, rel_err = 1e-8, max_dt = 100000, init_c = 1.0, crit_termination = 1e-12;
    int max_steps = 1000, integration_order = 5, verbosity = 0;
    bool polish = true, polish_exception_on_fail = false;
    double polish_reltol_rho = 0.05;
    bool calc_criticality = false;
    bool terminate_unstable = false;
    int revision = 1; ///< 1: the trace returns the array of vertices; 2: the vertices in "data" and the reason the trace stopped in "meta". Last member, so that positional aggregate initialization of the members before it is unchanged
};

struct MixVLEpxFlags {
    double atol = 1e-10,
    reltol = 1e-10,
    axtol = 1e-10,
    relxtol = 1e-10;
    int maxiter = 10;
};

struct MixVLETpFlags {
    double atol = 1e-10,
    reltol = 1e-10,
    axtol = 1e-10,
    relxtol = 1e-10,
    relaxation = 1.0;
    int maxiter = 10;
};

/// Why a binary VLE trace (isotherm or isobar) stopped
enum class VLE_trace_termination {
    max_steps, ///< The maximum number of steps was taken
    integration_failure, ///< The integrator threw an exception
    critical, ///< A phase reached the criticality condition (crit_termination)
    pressure_limit, ///< The pressure exceeded p_termination (isotherm only)
    not_finite, ///< A molar concentration is not finite
    negative_concentration ///< A molar concentration of either phase is negative, before or after polishing. A trace that runs past a pure-fluid end stops for this reason: the concentration of the component that vanishes there changes sign.
};

// The text of each value in the "termination_reason" of the output of the traces
NLOHMANN_JSON_SERIALIZE_ENUM( VLE_trace_termination, {
    {VLE_trace_termination::max_steps, "max_steps"},
    {VLE_trace_termination::integration_failure, "integration_failure"},
    {VLE_trace_termination::critical, "critical"},
    {VLE_trace_termination::pressure_limit, "pressure_limit"},
    {VLE_trace_termination::not_finite, "not_finite"},
    {VLE_trace_termination::negative_concentration, "negative_concentration"},
})

enum class VLE_return_code { unset, xtol_satisfied, functol_satisfied, maxfev_met, maxiter_met, notfinite_step };

struct MixVLEReturn {
    bool success = false;
    std::string message = "";
    Eigen::ArrayXd rhovecL, rhovecV;
    VLE_return_code return_code;
    int num_iter=-1, num_fev=-1;
    double T=-1;
    Eigen::ArrayXd r, initial_r;
};

}
