#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

using Catch::Approx;

#include "catch_fixtures.hpp"

#include "teqp/types.hpp"
#include "teqp/derivs.hpp"
#include "teqp/models/pcsaft.hpp"
#include "teqp/finite_derivs.hpp"
#include "teqp/cpp/teqpcpp.hpp"
#include "teqp/algorithms/critical_pure.hpp"
using namespace teqp::PCSAFT;
using namespace teqp;

#include "boost/multiprecision/cpp_bin_float.hpp"
#include "boost/multiprecision/cpp_complex.hpp"

TEST_CASE("Single alphar check value", "[PCSAFT]")
{
    std::vector<std::string> names = { "Methane" };
    auto model = PCSAFTMixture(names);
    double T = 200, Dmolar = 300;
    auto z = (Eigen::ArrayXd(1) << 1.0).finished();
    using tdx = teqp::TDXDerivatives<decltype(model), double>;
    CHECK(tdx::get_Ar00(model, T, Dmolar, z) == Approx(-0.032400020930842724));
    
    nlohmann::json j = {
        {"m", model.get_m()[0]},
        {"sigma / A", model.get_sigma_Angstrom()[0]},
        {"epsilon_over_k", model.get_epsilon_over_k_K()[0]}
    };
    PCSAFTPureGrossSadowski2001 pure(j);
    
    auto valpure = teqp::TDXDerivatives<decltype(pure), double>::get_Ar00(pure, T, Dmolar, z);
    CAPTURE(valpure);
    CHECK(valpure == Approx(-0.032400020930842724));
}

TEST_CASE("Pure with neon", "[PCSAFT]")
{
    PCSAFTPureGrossSadowski2001 pure(R"({"m": 1.593, "sigma / A": 3.445, "epsilon_over_k": 176.47})"_json);
    auto z = (Eigen::ArrayXd(1) << 1.0).finished();
    auto valpure = teqp::TDXDerivatives<decltype(pure), double>::get_Ar00(pure, 450.0, 10000.0, z);
    CAPTURE(valpure);
    CHECK(valpure == Approx(-3.00381333e-01));
    auto j = R"(
    {"kind": "PCSAFTPureGrossSadowski2001", "model": {"m": 1.593, "sigma / A": 3.445, "epsilon_over_k": 176.47}}
    )"_json;
    
    auto model = make_model(j);
    CHECK(model->get_Ar00(450.0, 10000.0, z) == Approx(-3.00381333e-01));
}

TEST_CASE("Check get_names and get_BibTeXKeys", "[PCSAFT]")
{
    std::vector<std::string> names = { "Methane" };
    auto model = PCSAFTMixture(names);
    CHECK(model.get_names()[0] == "Methane");
    CHECK(model.get_BibTeXKeys()[0] == "Gross-IECR-2001");
}

TEST_CASE("Check 0n derivatives", "[PCSAFT]")
{
    std::vector<std::string> names = { "Methane", "Ethane" };
    auto model = PCSAFTMixture(names);
    
    const double T = 100.0;
    const double rho = 126.1856883066021;
    const auto rhovec = (Eigen::ArrayXd(2) << rho, 0).finished();
    const auto molefrac = rhovec / rhovec.sum();
    
    using my_float_type = boost::multiprecision::number<boost::multiprecision::cpp_bin_float<100U>>;
    my_float_type D = rho, h = pow(my_float_type(10.0), -10);
    auto fD = [&](const auto& x) { return model.alphar(T, x, molefrac); };
    auto fTrecip = [&](const auto& x) { return model.alphar(forceeval(1.0/x), rho, molefrac); };
    using tdx = TDXDerivatives<decltype(model)>;
    
    SECTION("0n"){
        auto Ar02 = tdx::get_Ar02(model, T, rho, molefrac);
        auto Ar02n = tdx::get_Ar0n<2>(model, T, rho, molefrac)[2];
        auto Ar02mp = static_cast<double>((D * D) * centered_diff<2, 4>(fD, D, h));
        auto Ar02mcx = tdx::get_Ar0n<2, ADBackends::multicomplex>(model, T, rho, molefrac)[2];
        CAPTURE(Ar02);
        CAPTURE(Ar02n);
        CAPTURE(Ar02mp);
        CAPTURE(Ar02mcx);
        CHECK(std::abs(Ar02 - Ar02n) < 1e-13);
        CHECK(std::abs(Ar02 - Ar02mp) < 1e-13);
        CHECK(std::abs(Ar02 - Ar02mcx) < 1e-13);
        
        auto Ar01 = tdx::get_Ar01(model, T, rho, molefrac);
        auto Ar01n = tdx::get_Ar0n<1>(model, T, rho, molefrac)[1];
        auto Ar01mcx = tdx::get_Ar0n<1, ADBackends::multicomplex>(model, T, rho, molefrac)[1];
        auto Ar01csd = tdx::get_Ar01<ADBackends::complex_step>(model, T, rho, molefrac);
        auto Ar01mp = static_cast<double>(D * centered_diff<1, 4>(fD, D, h));
        CAPTURE(Ar01);
        CAPTURE(Ar01n);
        CAPTURE(Ar01mp);
        CAPTURE(Ar01mcx);
        CAPTURE(Ar01csd);
        CHECK(std::abs(Ar01 - Ar01n) < 1e-13);
        CHECK(std::abs(Ar01 - Ar01mp) < 1e-13);
        CHECK(std::abs(Ar01 - Ar01mcx) < 1e-13);
        CHECK(std::abs(Ar01 - Ar01csd) < 1e-13);
        
        auto Ar03 = tdx::get_Arxy<0, 3, ADBackends::autodiff>(model, T, rho, molefrac);
        auto Ar03n = tdx::get_Ar0n<3>(model, T, rho, molefrac)[3];
        auto Ar03mp = static_cast<double>((D * D * D) * centered_diff<3, 4>(fD, D, h));
        auto Ar03mcx = tdx::get_Ar0n<3, ADBackends::multicomplex>(model, T, rho, molefrac)[3];
        CAPTURE(Ar03);
        CAPTURE(Ar03n);
        CAPTURE(Ar03mp);
        CAPTURE(Ar03mcx);
        CHECK(std::abs(Ar03 - Ar03n) < 1e-13);
        CHECK(std::abs(Ar03 - Ar03mp) < 1e-13);
        CHECK(std::abs(Ar03 - Ar03mcx) < 1e-13);
        
        auto Ar04 = tdx::get_Arxy<0, 4, ADBackends::autodiff>(model, T, rho, molefrac);
        auto Ar04n = tdx::get_Ar0n<4>(model, T, rho, molefrac)[4];
        auto Ar04mp = static_cast<double>((D * D * D * D) * centered_diff<4, 4>(fD, D, h));
        auto Ar04mcx = tdx::get_Ar0n<4, ADBackends::multicomplex>(model, T, rho, molefrac)[4];
        CAPTURE(Ar04);
        CAPTURE(Ar04n);
        CAPTURE(Ar04mp);
        CAPTURE(Ar04mcx);
        CHECK(std::abs(Ar04 - Ar04n) < 1e-13);
        CHECK(std::abs(Ar04 - Ar04mp) < 1e-13);
        CHECK(std::abs(Ar04 - Ar04mcx) < 1e-13);
    }
    SECTION("10"){
        auto Ar10 = tdx::get_Ar10(model, T, rho, molefrac);
        auto Ar10n = tdx::get_Arn0<1>(model, T, rho, molefrac)[1];
        auto Ar10mcx = tdx::get_Arn0<1, ADBackends::multicomplex>(model, T, rho, molefrac)[1];
        my_float_type Tinv = 1/T;
        auto Ar10mp = static_cast<double>(Tinv * centered_diff<1, 4>(fTrecip, Tinv, h));
        CAPTURE(Ar10);
        CAPTURE(Ar10n);
        CAPTURE(Ar10mp);
        CAPTURE(Ar10mcx);
        CHECK(std::abs(Ar10 - Ar10n) < 1e-13);
        CHECK(std::abs(Ar10 - Ar10mp) < 1e-13);
        CHECK(std::abs(Ar10 - Ar10mcx) < 1e-13);
    }
    SECTION("20"){
        auto Ar20 = tdx::get_Ar20(model, T, rho, molefrac);
        auto Ar20n = tdx::get_Arn0<2>(model, T, rho, molefrac)[2];
        auto Ar20mcx = tdx::get_Arn0<2, ADBackends::multicomplex>(model, T, rho, molefrac)[2];
        my_float_type Tinv = 1/T;
        auto Ar20mp = static_cast<double>(Tinv * Tinv * centered_diff<2, 4>(fTrecip, Tinv, h));
        CAPTURE(Ar20);
        CAPTURE(Ar20n);
        CAPTURE(Ar20mp);
        CAPTURE(Ar20mcx);
        CHECK(std::abs(Ar20 - Ar20n) < 1e-13);
        CHECK(std::abs(Ar20 - Ar20mp) < 1e-13);
        CHECK(std::abs(Ar20 - Ar20mcx) < 1e-13);
    }
}

TEST_CASE("Check neff", "[virial]")
{
    double T = 298.15;
    double rho = 3.0;
    const Eigen::Array2d molefrac = { 0.5, 0.5 };
    auto f = [&T, &rho, &molefrac](const auto& model) {
        auto neff = TDXDerivatives<decltype(model)>::get_neff(model, T, rho, molefrac);
        CAPTURE(neff);
        CHECK(neff > 0);
        CHECK(neff < 100);
    };
    // This quantity is undefined for the van der Waals EOS because Ar20 is always 0
    //SECTION("vdW") {
    //    f(build_simple());
    //}
    SECTION("PCSAFT") {
        std::vector<std::string> names = { "Methane", "Ethane" };
        f(PCSAFTMixture(names));
    }
}

TEST_CASE("Check dBdT", "[virial]")
{
    double T = 298.15;
    const Eigen::Array2d molefrac = { 0.5, 0.5 };
    auto f = [&T, &molefrac](const auto& model) {
        auto dBdT = VirialDerivatives<decltype(model)>::template get_dmBnvirdTm<2,1>(model, T, molefrac);
        CAPTURE(dBdT);
        CHECK(std::isfinite(dBdT));
    };
    SECTION("PCSAFT") {
        std::vector<std::string> names = { "Methane", "Ethane" };
        f(PCSAFTMixture(names));
    }
}


TEST_CASE("Check PCSAFT with kij", "[PCSAFT]")
{
    std::vector<std::string> names = { "Methane", "Ethane" };
    Eigen::ArrayXXd kij_right(2, 2); kij_right.setZero();
    Eigen::ArrayXXd kij_bad(2, 20); kij_bad.setZero();

    // By default use the a & b matrices of Gross&Sadowski, IECR, 2001
    Eigen::Array<double, 3, 7> a = teqp::saft::PCSAFT::PCSAFTMatrices::GrossSadowski2001::a,
    b = teqp::saft::PCSAFT::PCSAFTMatrices::GrossSadowski2001::b;
    
    SECTION("No kij") {
        CHECK_NOTHROW(PCSAFTMixture(names));
    }
    SECTION("Correctly shaped kij matrix") {
        CHECK_NOTHROW(PCSAFTMixture(names, a, b, kij_right));
    }
    SECTION("Incorrectly shaped kij matrix") {
        CHECK_THROWS(PCSAFTMixture(names, a, b, kij_bad));
    }
}

TEST_CASE("Check PCSAFT with kij and coeffs", "[PCSAFT]")
{
    std::vector<teqp::PCSAFT::SAFTCoeffs> coeffs;
    std::vector<double> eoverk = { 120,130 }, m = { 1,2 }, sigma = { 0.9, 1.1 };
    for (auto i = 0; i < eoverk.size(); ++i) {
        teqp::PCSAFT::SAFTCoeffs c;
        c.m = m[i];
        c.sigma_Angstrom = sigma[i];
        c.epsilon_over_k = eoverk[i];
        coeffs.push_back(c);
    }

    Eigen::ArrayXXd kij_right(2, 2); kij_right.setZero();
    Eigen::ArrayXXd kij_bad(2, 20); kij_bad.setZero();
    
    // By default use the a & b matrices of Gross&Sadowski, IECR, 2001
    Eigen::Array<double, 3, 7> a = teqp::saft::PCSAFT::PCSAFTMatrices::GrossSadowski2001::a,
    b = teqp::saft::PCSAFT::PCSAFTMatrices::GrossSadowski2001::b;

    SECTION("No kij") {
        CHECK_NOTHROW(PCSAFTMixture(coeffs));
    }
    SECTION("Correctly shaped kij matrix") {
        CHECK_NOTHROW(PCSAFTMixture(coeffs, a, b, kij_right));
    }
    SECTION("Incorrectly shaped kij matrix") {
        CHECK_THROWS(PCSAFTMixture(coeffs, a, b, kij_bad));
    }
}

TEST_CASE("Check PCSAFT with dipole for acetone", "[PCSAFTD]")
{
    std::vector<teqp::PCSAFT::SAFTCoeffs> coeffs;
    std::vector<double> eoverk = { 232.99 }, m = { 2.7447 }, sigma = { 3.2742 };
    // The conversion factor with inputs in Debye, Angstroms, and K to non-dimensional quantity
    auto conv_factor = pow(3.33564e-30,2)/(4*EIGEN_PI*8.8541878128e-12*1.380649e-23*1e-30);
    conv_factor = 1e4/1.3807;
    auto muD = 2.88; // [D]
    auto mustar2 = conv_factor*muD*muD/(m[0]*eoverk[0]*pow(sigma[0], 3));
    
    for (auto i = 0; i < eoverk.size(); ++i) {
        teqp::PCSAFT::SAFTCoeffs c;
        c.m = m[i];
        c.sigma_Angstrom = sigma[i];
        c.epsilon_over_k = eoverk[i];
        c.mustar2 = mustar2;
        c.nmu = 1;
        coeffs.push_back(c);
    }
    auto z = (Eigen::ArrayXd(1) << 1.0).finished();
    auto model = PCSAFT::PCSAFTMixture(coeffs);
    auto alphar = model.alphar(300.0, 300.0, z);
    
    // Build from JSON
    nlohmann::json jcoeffs = nlohmann::json::array();
    jcoeffs.push_back({ {"name", "acetone"}, { "m", m[0] }, { "sigma_Angstrom", sigma[0]},{"epsilon_over_k", eoverk[0]}, {"BibTeXKey", "Gross-IECR-2001"}, {"(mu^*)^2", mustar2}, {"nmu", 1.0} });
    nlohmann::json jmodel = {
        {"coeffs", jcoeffs}
    };
    nlohmann::json j = {
        {"kind", "PCSAFT"},
        {"model", jmodel}
    };
    auto modelj = cppinterface::make_model(j);
    auto alpharj = modelj->get_Ar00(300.0, 300.0, z);
    
    double rhoc = 275/0.05808; // [kg/m^3] to [mol/m^3]
    auto crit = solve_pure_critical(model, 510.0, rhoc);
    CHECK(std::get<0>(crit) == Approx(520).margin(10));
    CHECK(alphar == alpharj);
}

TEST_CASE("Check PCSAFT with quadrupole for CO2", "[PCSAFTQ]")
{
    std::vector<teqp::PCSAFT::SAFTCoeffs> coeffs;
    std::vector<double> eoverk = { 163.33 }, m = { 1.5131 }, sigma = { 3.1869 };
    // The conversion factor with inputs in Debye, Angstroms, and K to non-dimensional quantity
    auto conv_factor = 1e-69/1.380649e-23/1e-50;
    auto QDA = 4.4; // [DA]
    auto conv_factorme = pow(3.33564e-40,2)/(4*EIGEN_PI*8.8541878128e-12*1.380649e-23*1e-50);
    auto Qstar2 = conv_factor*QDA*QDA/(m[0]*eoverk[0]*pow(sigma[0], 5));
    auto z = (Eigen::ArrayXd(1) << 1.0).finished();
    
    // Build from JSON
    nlohmann::json jcoeffs = nlohmann::json::array();
    jcoeffs.push_back({ {"name", "CO2"}, { "m", m[0] }, { "sigma_Angstrom", sigma[0]},{"epsilon_over_k", eoverk[0]}, {"BibTeXKey", "Gross-IECR-2001"}, {"(Q^*)^2", Qstar2}, {"nQ", 1.0} });
    nlohmann::json jmodel = {
        {"coeffs", jcoeffs}
    };
    nlohmann::json j = {
        {"kind", "PCSAFT"},
        {"model", jmodel}
    };
    auto modelj = cppinterface::make_model(j);
    auto alpharj = modelj->get_Ar00(300.0, 300.0, z);
    
    for (auto i = 0; i < eoverk.size(); ++i) {
        teqp::PCSAFT::SAFTCoeffs c;
        c.m = m[i];
        c.sigma_Angstrom = sigma[i];
        c.epsilon_over_k = eoverk[i];
        c.Qstar2 = Qstar2;
        c.nQ = 1;
        coeffs.push_back(c);
    }
    
    auto model = PCSAFT::PCSAFTMixture(coeffs);
    auto alphar = model.alphar(300.0, 300.0, z);
    CHECK(alpharj == Approx(alphar));
    
    double rhoc = 275/0.05808; // [kg/m^3] to [mol/m^3]
    auto crit = solve_pure_critical(model, 310.0, rhoc);
    CHECK(std::get<0>(crit) == Approx(305).margin(1));
}

TEST_CASE("Check PCSAFT with quadrupoles against Clapeyron and FeOs", "[PCSAFTQ],[GrossVrabec]")
{
    // CO2 and CS2 with the parameters from Gross, AICHEJ, 2005
    std::vector<double> m = { 1.5131, 1.5876 }, sigma = { 3.1869, 3.7106 }, eoverk = { 163.33, 342.08 }, QDA = { 4.4, 4.26 };
    auto conv_factor = 1e-69/1.380649e-23/1e-50;
    
    struct Point{
        double T, rho; // [K], [mol/m^3]
        double alpha2, alpha3, alpha, alphar; // Clapeyron.jl 0.6.32: a_2_qq, a_3_qq, a_qq, a_res
        double alpha_FeOs, alphar_FeOs; // FeOs 0.12.0: quadrupole contribution, and the sum of all contributions
    };
    auto check = [&](const std::vector<double>& molefracs, const std::vector<Point>& points){
        auto N = static_cast<Eigen::Index>(molefracs.size());
        Eigen::ArrayXd z = Eigen::Map<const Eigen::ArrayXd>(molefracs.data(), N);
        Eigen::ArrayXd m_ = Eigen::Map<const Eigen::ArrayXd>(m.data(), N);
        Eigen::ArrayXd sigma_ = Eigen::Map<const Eigen::ArrayXd>(sigma.data(), N);
        Eigen::ArrayXd eoverk_ = Eigen::Map<const Eigen::ArrayXd>(eoverk.data(), N);
        Eigen::ArrayXd Qstar2(N), nQ = Eigen::ArrayXd::Ones(N);
        std::vector<teqp::PCSAFT::SAFTCoeffs> coeffs;
        for (auto i = 0; i < N; ++i) {
            Qstar2[i] = conv_factor*QDA[i]*QDA[i]/(m[i]*eoverk[i]*pow(sigma[i], 5));
            teqp::PCSAFT::SAFTCoeffs c;
            c.m = m[i];
            c.sigma_Angstrom = sigma[i];
            c.epsilon_over_k = eoverk[i];
            c.Qstar2 = Qstar2[i];
            c.nQ = nQ[i];
            coeffs.push_back(c);
        }
        auto model = PCSAFT::PCSAFTMixture(coeffs);
        auto quad = teqp::saft::polar_terms::GrossVrabec::QuadrupolarContributionGross(m_, sigma_, eoverk_, Qstar2, nQ);
        for (const auto& pt : points){
            CAPTURE(pt.T, pt.rho);
            double rhoN_A3 = pt.rho*N_A*1e-30;
            Eigen::ArrayXd d = sigma_*(1.0 - 0.12*exp(-3.0*eoverk_/pt.T));
            double eta = EIGEN_PI/6.0*rhoN_A3*(z*m_*d.cube()).sum();
            auto terms = quad.eval(pt.T, rhoN_A3, eta, z);
            double alphar = model.alphar(pt.T, pt.rho, z);
            
            // Clapeyron has the same digits in the coefficients of the J integrals as teqp (from the
            // paper), so the values must agree to within rounding
            CHECK_THAT(terms.alpha2, WithinRel(pt.alpha2, 1e-13));
            CHECK_THAT(terms.alpha3, WithinRel(pt.alpha3, 1e-13));
            CHECK_THAT(terms.alpha, WithinRel(pt.alpha, 1e-13));
            CHECK_THAT(alphar, WithinRel(pt.alphar, 1e-13));
            
            // FeOs has more digits in these coefficients, and that is what limits the agreement
            CHECK_THAT(terms.alpha, WithinRel(pt.alpha_FeOs, 1e-7));
            CHECK_THAT(alphar, WithinRel(pt.alphar_FeOs, 3e-8));
        }
    };
    SECTION("pure CO2"){
        check({1.0}, {
            {220.0, 500.0, -0.029414921699364553, -0.0001541305328025638, -0.029569864111142184, -0.10844191385348244, -0.02956986259208453, -0.10844191233626663},
            {220.0, 25000.0, -1.9377323383058949, 1.0030710963605749, -1.2767961879581664, -3.3925615226918469, -1.2767961812216775, -3.3925615161507361},
            {300.0, 8000.0, -0.25983466046991699, 0.013813616530183901, -0.24671834780634172, -0.82020098677964015, -0.24671834377006177, -0.82020098276208064},
            {300.0, 20000.0, -0.76300670198466047, 0.21016305793379406, -0.59822987853865428, -1.5175102905924671, -0.59822988373726382, -1.5175102958628277},
            {400.0, 8000.0, -0.15748720715734835, 0.0054924458106504377, -0.15217985783226259, -0.42075544481953076, -0.15217985620387625, -0.4207554432043224}
        });
    }
    SECTION("CO2 + CS2"){
        check({0.3, 0.7}, {
            {300.0, 500.0, -0.0069810881498770707, -1.020278080373162e-05, -0.0069913058637532336, -0.19822457155928119, -0.0069913054677793957, -0.19822457116757206},
            {300.0, 12000.0, -0.17751881690036914, 0.029141163998142903, -0.15248685409093482, -3.3770050018173019, -0.15248685071761753, -3.3770049985512189},
            {400.0, 8000.0, -0.065644402602194424, 0.004099353717733038, -0.061785998064571579, -1.501833413324809, -0.061785996910487369, -1.5018334122134005}
        });
    }
}

TEST_CASE("Check that the Gross-Vrabec polar terms throw when alpha2 is zero", "[PCSAFTQ],[GrossVrabec]")
{
    // CO2 with a quadrupole and methane without, from Gross, AICHEJ, 2005 and Gross and Sadowski, IECR, 2001
    std::vector<double> eoverk = { 169.33, 150.03 }, m = { 1.5131, 1.0 }, sigma = { 3.1869, 3.7039 };
    auto conv_factor = 1e-69/1.380649e-23/1e-50;
    auto QDA = 4.4; // [DA]
    auto Qstar2 = conv_factor*QDA*QDA/(m[0]*eoverk[0]*pow(sigma[0], 5));
    std::vector<teqp::PCSAFT::SAFTCoeffs> coeffs;
    for (auto i = 0; i < eoverk.size(); ++i) {
        teqp::PCSAFT::SAFTCoeffs c;
        c.m = m[i];
        c.sigma_Angstrom = sigma[i];
        c.epsilon_over_k = eoverk[i];
        c.Qstar2 = (i == 0) ? Qstar2 : 0.0;
        c.nQ = (i == 0) ? 1 : 0;
        coeffs.push_back(c);
    }
    auto model = PCSAFT::PCSAFTMixture(coeffs);
    using tdx = teqp::TDXDerivatives<decltype(model), double, Eigen::ArrayXd>;
    using vd = teqp::VirialDerivatives<decltype(model), double, Eigen::ArrayXd>;
    double T = 300;

    SECTION("zero density"){
        auto z = (Eigen::ArrayXd(2) << 1.0, 0.0).finished();
        CHECK_THROWS_AS(model.alphar(T, 0.0, z), teqp::InvalidArgument);
        CHECK_THROWS_AS(vd::get_Bnvir<2>(model, T, z), teqp::InvalidArgument);
        // Small nonzero density is finite and unchanged
        double rhotest = 1e-6;
        auto B2 = tdx::get_Ar01(model, T, rhotest, z)/rhotest;
        CHECK(std::isfinite(B2));
        CHECK_THAT(B2, WithinRel(-1.3041073475126292e-4, 1e-12));
    }
    SECTION("mole fraction of zero for the quadrupolar component"){
        auto z = (Eigen::ArrayXd(2) << 0.0, 1.0).finished();
        CHECK_THROWS_AS(model.alphar(T, 300.0, z), teqp::InvalidArgument);
        auto zdilute = (Eigen::ArrayXd(2) << 1e-10, 1.0-1e-10).finished();
        auto alphar = model.alphar(T, 300.0, zdilute);
        CHECK(std::isfinite(alphar));
        CHECK_THAT(alphar, WithinRel(-0.013636036692277993, 1e-12));
    }
    SECTION("SAFT-VR-Mie with the dipolar, quadrupolar and cross terms"){
        auto j = nlohmann::json::parse(R"({"kind": "SAFT-VR-Mie", "model": {"coeffs": [{"name": "R1234YF", "BibTeXKey": "Paricaud", "m": 1.3656, "sigma_Angstrom": 4.5307, "epsilon_over_k": 299.424, "lambda_r": 21.7779, "lambda_a": 6.0, "mu_D": 2.2814, "nmu": 1.0, "Q_DA": 1.4151, "nQ": 1.0}], "polar_model": "GrossVrabec"}})");
        auto modelvrm = teqp::cppinterface::make_model(j);
        auto z = (Eigen::ArrayXd(1) << 1.0).finished();
        CHECK_THROWS_AS(modelvrm->get_Ar00(T, 0.0, z), teqp::InvalidArgument);
        CHECK_THROWS_AS(modelvrm->get_Bnvir(2, T, z), teqp::InvalidArgument);
        double rhotest = 1e-6;
        auto B2 = modelvrm->get_Ar01(T, rhotest, z)/rhotest;
        CHECK(std::isfinite(B2));
        CHECK_THAT(B2, WithinRel(-3.7489312067581694e-4, 1e-12));
    }
}

TEST_CASE("Check PCSAFT with kmat options", "[PCSAFT],[kmat]")
{
    SECTION("null; ok"){
        auto j = nlohmann::json::parse(R"({
            "kind": "PCSAFT",
            "model": {
                "names": ["Methane"],
                "kmat": null
            }
        })");
        CHECK_NOTHROW(teqp::cppinterface::make_model(j));
    }
    SECTION("empty; ok"){
        auto j = nlohmann::json::parse(R"({
            "kind": "PCSAFT",
            "model": {
                "names": ["Methane"],
                "kmat": []
            }
        })");
        CHECK_NOTHROW(teqp::cppinterface::make_model(j));
    }
    SECTION("empty for two components; ok"){
        auto j = nlohmann::json::parse(R"({
            "kind": "PCSAFT",
            "model": {
                "names": ["Methane","Ethane"],
                "kmat": []
            }
        })");
        CHECK_NOTHROW(teqp::cppinterface::make_model(j));
    }
    SECTION("wrong size for two components; fail"){
        auto j = nlohmann::json::parse(R"({
            "kind": "PCSAFT",
            "model": {
                "names": ["Methane","Ethane","Propane"],
                "kmat": [0.001]
            }
        })");
        CHECK_THROWS(teqp::cppinterface::make_model(j));
    }
}


TEST_CASE("Check virials and temperature derivatives", "[PCSAFT],[B]")
{
    auto j = nlohmann::json::parse(R"({
        "kind": "PCSAFT",
        "model": {
            "names": ["Methane"]
        }
    })");
    CHECK_NOTHROW(teqp::cppinterface::make_model(j));
    auto model = teqp::cppinterface::make_model(j);
    double rhotest = 1e-6; double Tspec = 100;
    Eigen::ArrayXd z(1); z[0] = 1.0;
    
    auto Bnondilute = model->get_Ar01(Tspec, rhotest, z)/rhotest;
    auto B = model->get_dmBnvirdTm(2, 0, Tspec, z);
    CHECK_THAT(B, WithinRel(Bnondilute, 1e-8));

    auto TdBdTnondilute = -model->get_Ar10(Tspec, rhotest, z)/rhotest;
    auto TdBdT = Tspec*model->get_dmBnvirdTm(2, 1, Tspec, z);
    CHECK_THAT(TdBdT, WithinRel(TdBdTnondilute, 1e-8));
    
    auto tau2d2Bdtau2nondilute = model->get_Ar20(Tspec, rhotest, z)/rhotest;
    auto T2d2BdT2 = Tspec*Tspec*model->get_dmBnvirdTm(2, 2, Tspec, z);
    auto tau2d2Bdtau2 = T2d2BdT2 + 2*TdBdT;
    CHECK_THAT(tau2d2Bdtau2, WithinRel(tau2d2Bdtau2nondilute, 1e-8));
    
    auto Cnondilute = model->get_Ar02(Tspec, rhotest, z)/(rhotest*rhotest);
    auto C = model->get_dmBnvirdTm(3, 0, Tspec, z);
    CHECK_THAT(C, WithinRel(Cnondilute, 1e-6));
    
    auto dCdTnondilute = -model->get_Ar12(Tspec, rhotest, z)/(rhotest*rhotest);
    auto dCdT = Tspec*model->get_dmBnvirdTm(3, 1, Tspec, z);
    CHECK_THAT(dCdT, WithinRel(dCdTnondilute, 1e-6));
    
    CHECK(std::isfinite(model->get_dmBnvirdTm(3, 2, Tspec, z)));
}
