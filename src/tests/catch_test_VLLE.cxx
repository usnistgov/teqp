#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

using Catch::Approx;

#include "teqp/algorithms/VLLE.hpp"
#include "teqp/cpp/teqpcpp.hpp"
#include "teqp/models/multifluid.hpp"
#include "teqp/models/multifluid_ancillaries.hpp"

using namespace teqp;

#include "test_common.in"
#include "catch_VLE_fixtures.hpp"

TEST_CASE("Test intersection for trisectrix", "[VLLE]"){
    // As in the examples in https://doi.org/10.1021/acs.iecr.1c04703
    Eigen::ArrayXd t = Eigen::ArrayXd::LinSpaced(300, -3, 3);
    double a = 0.5;
    Eigen::ArrayXd x = a*(t.pow(2)-3)/(t.pow(2)+1);
    Eigen::ArrayXd y = a*t*(t.pow(2)-3)/(t.pow(2)+1);
    auto intersections = teqp::VLLE::get_self_intersections(x,y);
    CHECK(intersections.size() == 1);
    
    Eigen::ArrayXd y2 = 0.1*t + 0.1;
    auto crintersections = teqp::VLLE::get_cross_intersections(x,y,t,y2);
    CHECK(crintersections.size() == 3);
}

namespace {

// The temperature of the isotherms of nitrogen + ethane in these tests
const double T_isotherm = 120.3420; // K

// The options of the isotherm traces of nitrogen + ethane in these tests
TVLEOptions isotherm_options(){
    TVLEOptions opt; opt.p_termination = 1e8; opt.crit_termination = 1e-4; opt.calc_criticality = true;
    return opt;
}

// Isotherms of nitrogen + ethane at T traced from pure nitrogen and from pure ethane, in this order
auto isotherm_traces(const cppinterface::AbstractModel& model, double T, const TVLEOptions& opt = isotherm_options()){
    std::vector<nlohmann::json> traces;
    for (int ipure : {0, 1}){
        auto [rhovecL, rhovecV] = pure_saturation_T(nitrogen_ethane[ipure], ipure, T);
        traces.push_back(model.trace_VLE_isotherm_binary(T, rhovecL, rhovecV, opt));
    }
    return traces;
}

// Isobars of nitrogen + ethane at p traced from pure ethane and from pure nitrogen, in this order
auto isobar_traces(const cppinterface::AbstractModel& model, double p, std::optional<PVLEOptions> options = std::nullopt){
    std::vector<nlohmann::json> traces;
    for (int ipure : {1, 0}){
        auto [T0, rhovecL, rhovecV] = pure_saturation_p(nitrogen_ethane[ipure], ipure, p);
        traces.push_back(model.trace_VLE_isobar_binary(p, T0, rhovecL, rhovecV, options));
    }
    return traces;
}

}

TEST_CASE("Test VLLE for nitrogen + ethane for isotherm", "[VLLE]")
{
    auto model = cppinterface::make_multifluid_model(nitrogen_ethane, FLUIDDATAPATH);
    auto traces = isotherm_traces(*model, T_isotherm);
    auto VLLEsoln = VLLE::find_VLLE_T_binary(*model, traces);
    CHECK(VLLEsoln.size() == 1);
    // Molar concentrations of the first component in each phase
    std::valarray<double> rho0s(3);
    int i = 0;
    for (auto phase: VLLEsoln[0].at("polished")){
        rho0s[i] = phase[0];
        i++;
    }
    CHECK(rho0s.min() == Approx(3669.84793));
    CHECK(rho0s.max() == Approx(19890.1584));
}

TEST_CASE("Test VLLE for nitrogen + ethane for isotherm with single-point traces", "[VLLE]")
{
    auto model = cppinterface::make_multifluid_model(nitrogen_ethane, FLUIDDATAPATH);
    auto traces = isotherm_traces(*model, T_isotherm);
    for (auto& trace : traces){
        trace.get_ref<nlohmann::json::array_t&>().resize(1); // Keep only one point
    }
    auto VLLEsoln = VLLE::find_VLLE_T_binary(*model, traces);
    REQUIRE(VLLEsoln.size() == 0);
}

TEST_CASE("Test VLLE for nitrogen + ethane for isobar", "[VLLE]")
{
    auto model = cppinterface::make_multifluid_model(nitrogen_ethane, FLUIDDATAPATH);
    auto traces = isobar_traces(*model, p_isobar);
    auto VLLEsoln = VLLE::find_VLLE_p_binary(*model, traces);
    CHECK(VLLEsoln.size() == 1);
    CHECK(VLLEsoln[0].at("polished")[3].get<double>() == Approx(125.14).margin(0.1));
}

TEST_CASE("Test VLLE tracing", "[VLLE]")
{
    auto model = cppinterface::make_multifluid_model(nitrogen_ethane, FLUIDDATAPATH);
    double T = 118.0;
    auto traces = isotherm_traces(*model, T);
    auto VLLEsoln = VLLE::find_VLLE_T_binary(*model, traces);
    CHECK(VLLEsoln.size() == 1);
    
    auto get_array = [](const nlohmann::json& j){ Eigen::ArrayXd o(j.size()); for (auto i = 0; i < o.size(); ++i){ o[i] = j[i]; } return o; };
    
    {
        // Trace to the temperature from above
        auto rhovecV = get_array(VLLEsoln[0].at("polished")[0]),
             rhovecL1 = get_array(VLLEsoln[0].at("polished")[1]),
             rhovecL2 = get_array(VLLEsoln[0].at("polished")[2]);
        double Tincrement = 0.001;
        for (; T <= T_isotherm; T += Tincrement){
            auto [drhovecV, drhovecL1, drhovecL2] = VLLE::get_drhovecdT_VLLE_binary(*model, T, rhovecV, rhovecL1, rhovecL2);
            rhovecV += drhovecV*Tincrement;
            rhovecL1 += drhovecL1*Tincrement;
            rhovecL2 += drhovecL2*Tincrement;
        }
        CHECK(rhovecV[0] == Approx(3669.84793));
        CHECK(rhovecL2[0] == Approx(5640.76015).margin(0.5));
        CHECK(rhovecL1[0] == Approx(19890.1584));
    }
    
    teqp::VLLE::VLLETracerOptions flags; flags.verbosity = 0; flags.init_dT = 0.01; flags.T_limit = 140;
    auto rhovecV = get_array(VLLEsoln[0].at("polished")[0]),
         rhovecL1 = get_array(VLLEsoln[0].at("polished")[1]),
         rhovecL2 = get_array(VLLEsoln[0].at("polished")[2]);
    auto trace = trace_VLLE_binary(*model, 118.0, rhovecV, rhovecL1, rhovecL2, flags);
//    std::cout << trace.dump(1) << std::endl;
}

namespace {

// Number of vertices of a trace in which a molar concentration is below zero
int negative_vertices(const nlohmann::json& trace){
    int count = 0;
    for (auto& vertex : trace){
        auto rhoL = vertex.at("rhoL / mol/m^3").get<std::valarray<double>>();
        auto rhoV = vertex.at("rhoV / mol/m^3").get<std::valarray<double>>();
        if (rhoL.min() < 0 || rhoV.min() < 0){ count++; }
    }
    return count;
}

}

TEST_CASE("VLE traces stop before a state with a negative molar concentration", "[VLLE],[trace]")
{
    auto model = cppinterface::make_multifluid_model(nitrogen_ethane, FLUIDDATAPATH);
    // The isobar at 29 bar from pure nitrogen reaches a state whose vapor concentrations are both negative; its mole
    // fractions are in [0, 1]
    for (auto& trace : isobar_traces(*model, p_isobar)){
        CAPTURE(trace.size());
        CHECK(negative_vertices(trace) == 0);
    }
    for (auto& trace : isotherm_traces(*model, T_isotherm)){
        CAPTURE(trace.size());
        CHECK(negative_vertices(trace) == 0);
    }
}

TEST_CASE("VLE traces report why they stopped", "[VLLE],[trace]")
{
    auto model = cppinterface::make_multifluid_model(nitrogen_ethane, FLUIDDATAPATH);
    TVLEOptions opt = isotherm_options(); opt.revision = 2;
    auto traces = isotherm_traces(*model, T_isotherm, opt);
    // Both isotherms at 120.342 K end at a critical point
    CHECK(traces[0].at("meta").at("termination_reason") == "critical");
    CHECK(traces[1].at("meta").at("termination_reason") == "critical");
    opt.max_steps = 3;
    auto short_traces = isotherm_traces(*model, T_isotherm, opt);
    CHECK(short_traces[0].at("meta").at("termination_reason") == "max_steps");

    // The isobar returns its reason with revision 2, and the plain array of vertices with revision 1
    PVLEOptions popt; popt.revision = 2; popt.max_steps = 3;
    auto short_isobars = isobar_traces(*model, p_isobar, popt);
    CHECK(short_isobars[0].at("meta").at("termination_reason") == "max_steps");
    CHECK(short_isobars[0].at("data").is_array());
    popt.revision = 1;
    CHECK(isobar_traces(*model, p_isobar, popt)[0].is_array());

    // The isobar from pure nitrogen stops at the state with negative vapor concentrations
    PVLEOptions full; full.revision = 2;
    auto isobars = isobar_traces(*model, p_isobar, full);
    CHECK(isobars[1].at("meta").at("termination_reason") == "negative_concentration");
    CHECK(negative_vertices(isobars[1].at("data")) == 0);
}

TEST_CASE("A VLE trace that runs past a pure-fluid end reports a negative concentration", "[VLLE],[trace]")
{
    // Nitrogen + methane at 110 K, below both critical temperatures: the isotherm from pure methane ends at pure
    // nitrogen, where the concentration of methane changes sign
    const std::vector<std::string> names = {"Nitrogen", "Methane"};
    const double T = 110.0;
    auto model = cppinterface::make_multifluid_model(names, FLUIDDATAPATH);
    auto [rhovecL, rhovecV] = pure_saturation_T(names[1], 1, T);
    TVLEOptions opt; opt.revision = 2;
    auto trace = model->trace_VLE_isotherm_binary(T, rhovecL, rhovecV, opt);
    CAPTURE(trace.at("data").size(), trace.at("data").back().dump());
    CHECK(trace.at("meta").at("termination_reason") == "negative_concentration");
    CHECK(negative_vertices(trace.at("data")) == 0);
    // The last stored vertex is next to pure nitrogen
    CHECK(trace.at("data").back().at("xL_0 / mole frac.").get<double>() > 0.99);
}

namespace {

// The VLLE polishers with the tolerances of these tests
auto polish_p(const cppinterface::AbstractModel& model, double p, double T, const Eigen::ArrayXd& rhovecV, const Eigen::ArrayXd& rhovecL1, const Eigen::ArrayXd& rhovecL2, int maxiter){
    return VLLE::mix_VLLE_p(model, p, T, rhovecV, rhovecL1, rhovecL2, polish_tol, polish_tol, polish_tol, polish_tol, maxiter);
}
auto polish_T(const cppinterface::AbstractModel& model, double T, const Eigen::ArrayXd& rhovecV, const Eigen::ArrayXd& rhovecL1, const Eigen::ArrayXd& rhovecL2, int maxiter){
    return VLLE::mix_VLLE_T(model, T, rhovecV, rhovecL1, rhovecL2, polish_tol, polish_tol, polish_tol, polish_tol, maxiter);
}

}

TEST_CASE("The VLLE finder returns only solutions whose polish converged", "[VLLE]")
{
    auto model = cppinterface::make_multifluid_model(nitrogen_ethane, FLUIDDATAPATH);
    // Two straight traces that cross once, at yN2 of the VLLE state at 29 bar, with densities 1 % away from it
    const auto& s = nitrogen_ethane_29bar;
    const Eigen::ArrayXd rhoV = s.rhovecV*1.01, rhoL1 = s.rhovecL1*0.99, rhoL2 = s.rhovecL2*1.01;
    const double y = rhoV[0]/rhoV.sum(), dy = 1e-4;
    auto vertex = [&](double yN2, double T, const Eigen::ArrayXd& rhoL){
        Eigen::ArrayXd rhoV_ = (Eigen::ArrayXd(2) << yN2, 1-yN2).finished()*rhoV.sum();
        return nlohmann::json{{"T / K", T}, {"pL / Pa", s.p}, {"rhoL / mol/m^3", rhoL}, {"rhoV / mol/m^3", rhoV_}};
    };
    std::vector<nlohmann::json> traces = {
        nlohmann::json::array({vertex(y-dy, s.T-1, rhoL1), vertex(y+dy, s.T+1, rhoL1)}),
        nlohmann::json::array({vertex(y-dy, s.T+1, rhoL2), vertex(y+dy, s.T-1, rhoL2)})
    };
    std::vector<double> x1{y-dy, y+dy}, T1{s.T-1, s.T+1}, x2{y-dy, y+dy}, T2{s.T+1, s.T-1};
    REQUIRE(VLLE::get_cross_intersections(x1, T1, x2, T2).size() == 1);

    // One polishing step does not converge, so the crossing is not a solution
    VLLE::VLLEFinderOptions one_step; one_step.max_steps = 1;
    auto unconverged = VLLE::find_VLLE_p_binary(*model, traces, one_step);
    CHECK(unconverged.size() == 0);

    // With the default number of steps the polish converges: one more Newton step of the polisher from the solution
    // changes the temperature and the concentrations by less than 1e-8 of their values
    auto solutions = VLLE::find_VLLE_p_binary(*model, traces);
    REQUIRE(solutions.size() == 1);
    auto phase = [&](int k){ auto v = solutions[0].at("polished")[k].get<std::vector<double>>(); return Eigen::ArrayXd(Eigen::Map<Eigen::ArrayXd>(v.data(), v.size())); };
    const double T = solutions[0].at("polished")[3].get<double>();
    CHECK(T == Approx(125.14).margin(0.1));
    auto [code_step, T_step, rhoV_step, rhoL1_step, rhoL2_step] = polish_p(*model, s.p, T, phase(0), phase(1), phase(2), 1);
    CAPTURE(T_step - T, (rhoV_step - phase(0)).eval(), (rhoL1_step - phase(1)).eval(), (rhoL2_step - phase(2)).eval());
    CHECK(std::abs(T_step - T) < 1e-8*T);
    CHECK(((rhoV_step - phase(0)).abs() < 1e-8*phase(0)).all());
    CHECK(((rhoL1_step - phase(1)).abs() < 1e-8*phase(1)).all());
    CHECK(((rhoL2_step - phase(2)).abs() < 1e-8*phase(2)).all());
}

TEST_CASE("A VLLE polishing step that is negative in every variable is not convergence", "[VLLE]")
{
    auto model = cppinterface::make_multifluid_model(nitrogen_ethane, FLUIDDATAPATH);
    const auto& s = nitrogen_ethane_29bar;
    auto [code, T, rhoV, rhoL1, rhoL2] = polish_p(*model, s.p, s.T, s.rhovecV, s.rhovecL1, s.rhovecL2, 20);
    REQUIRE(VLLE::polish_converged(code));

    // Starting with all densities (and T) 0.1 % above the solution, the first Newton step is negative in every
    // variable and about 1e-3 of it, far above the step tolerance polish_tol, so one step has not converged
    const double f = 1.001;
    SECTION("mix_VLLE_p"){
        auto [code_step, T_step, rhoV_step, rhoL1_step, rhoL2_step] = polish_p(*model, s.p, T*f, rhoV*f, rhoL1*f, rhoL2*f, 1);
        CHECK((rhoV_step < rhoV*f).all());
        CHECK((rhoL1_step < rhoL1*f).all());
        CHECK((rhoL2_step < rhoL2*f).all());
        CHECK(T_step < T*f);
        CHECK(code_step == VLLE::VLLE_return_code::maxiter_met);
    }
    SECTION("mix_VLLE_T"){
        auto [code_step, rhoV_step, rhoL1_step, rhoL2_step] = polish_T(*model, T, rhoV*f, rhoL1*f, rhoL2*f, 1);
        CHECK((rhoV_step < rhoV*f).all());
        CHECK((rhoL1_step < rhoL1*f).all());
        CHECK((rhoL2_step < rhoL2*f).all());
        CHECK(code_step == VLLE::VLLE_return_code::maxiter_met);
    }
}
