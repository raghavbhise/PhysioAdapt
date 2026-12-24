/**
 * Standalone desktop C++ parity replay check (Blueprint T08).
 * Compile:
 *   g++ -std=c++17 -O2 -I firmware/include firmware/src/engines.cpp firmware/replay_test.cpp -o firmware/replay_test
 */
#include "core_types.h"

#include <cmath>
#include <iostream>

int main() {
    using namespace physioadapt;
    constexpr double kTol = 1e-5;

    // Parity Case 1: Fresh state (matches data/fixtures/parity_fixture.json)
    StateSnapshot s1{0.40, 0.20, true};
    ModelWeights w1{1.00, 0.30, 0.20, 1};
    auto cap1 = estimate_capacity(s1, w1, 1.0, 0.0);
    auto cost1 = predict_cost(1.00, 30, s1, w1);
    auto obs1 = evaluate_response(58.0, 128.0, 140.0, 118.0, 30, true);
    auto cal1 = nlms_update(w1, cost1.predicted_cost, obs1.observed_cost, cost1.x0, cost1.x1, cost1.x2, obs1.valid, false);

    auto check = [&](const char* name, double got, double expected) {
        if (std::fabs(got - expected) > kTol) {
            std::cerr << "FAIL " << name << ": got=" << got << " expected=" << expected << "\n";
            return false;
        }
        std::cout << "OK   " << name << ": " << got << "\n";
        return true;
    };

    bool ok = true;
    ok &= check("cap1.gross", cap1.gross_capacity, 91.6);
    ok &= check("cost1.predicted", cost1.predicted_cost, 34.8);
    ok &= check("obs1.cost", obs1.observed_cost, 37.75);
    ok &= check("cal1.applied", cal1.applied ? 1.0 : 0.0, 1.0);
    ok &= check("cal1.error", cal1.error, 2.95);
    return ok ? 0 : 1;
}
