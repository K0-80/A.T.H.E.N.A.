#pragma once

#include "HandTracker.hpp"
#include "OneEuroFilter.hpp"

#include <array>
#include <chrono>

namespace handmotioncap
{
    struct ProcessedHand
    {
        std::array<std::array<float, 3>, 21> normalizedPoints{};
        std::array<float, 5> curlAnglesDegrees{};
        std::array<float, 4> thumbOppositionDistances{};
        std::array<bool, 4> fingerExtended{};
        float imageCenterX = 0.0F;
        float imageCenterY = 0.0F;
        float detectionConfidence = 0.0F;
        float presenceConfidence = 0.0F;
        Handedness handedness = Handedness::Unknown;
    };

    class LandmarkProcessor
    {
    public:
        ProcessedHand Process(const HandLandmarks& hand,
            std::chrono::steady_clock::time_point timestamp);
        void Reset() noexcept;

    private:
        std::array<std::array<OneEuroFilter, 3>, 21> filters_{};
    };
}
