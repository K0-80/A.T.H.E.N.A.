#include "GestureClassifier.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace
{
    void Require(const bool condition, const char* message)
    {
        if (!condition)
        {
            std::cerr << "Test failure: " << message << '\n';
            std::exit(EXIT_FAILURE);
        }
    }
}

int main()
{
    using namespace handmotioncap;
    using Clock = std::chrono::steady_clock;

    GestureClassifier classifier;
    std::vector<GestureId> emitted;
    classifier.onGestureDetected = [&emitted](const GestureEvent& event)
    {
        emitted.push_back(event.id);
    };

    ProcessedHand peace;
    peace.fingerExtended = { true, true, false, false };
    peace.thumbOppositionDistances.fill(1.0F);
    for (int frame = 0; frame < 3; ++frame)
    {
        classifier.Update(peace, Clock::now(), 1.0, 5.0);
    }

    Require(classifier.StableGesture() == GestureId::TWO_PEACE,
        "a static pose should become stable after three frames");
    Require(emitted.size() == 1 && emitted.front() == GestureId::TWO_PEACE,
        "a stable pose should emit one transition event");

    ProcessedHand unrecognized;
    unrecognized.fingerExtended = { false, true, true, false };
    unrecognized.thumbOppositionDistances.fill(1.0F);
    for (int frame = 0; frame < 3; ++frame)
    {
        classifier.Update(unrecognized, Clock::now(), 1.0, 5.0);
    }

    Require(classifier.StableGesture() == GestureId::NONE,
        "an unrecognized pose should debounce to NONE");
    Require(emitted.size() == 2 && emitted.back() == GestureId::NONE,
        "NONE should be emitted once on the stable-state transition");
    Require(std::string(GestureName(GestureId::SWIPE_LEFT)) == "SWIPE_LEFT",
        "gesture IDs should have stable display names");
    return 0;
}
