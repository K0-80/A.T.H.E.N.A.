#include "LandmarkProcessor.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace handmotioncap
{
    namespace
    {
        float Distance3(const std::array<float, 3>& left, const std::array<float, 3>& right)
        {
            const float dx = left[0] - right[0];
            const float dy = left[1] - right[1];
            const float dz = left[2] - right[2];
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        }

        float AngleDegrees(const std::array<float, 3>& first, const std::array<float, 3>& middle,
            const std::array<float, 3>& last)
        {
            const float ax = middle[0] - first[0];
            const float ay = middle[1] - first[1];
            const float az = middle[2] - first[2];
            const float bx = last[0] - middle[0];
            const float by = last[1] - middle[1];
            const float bz = last[2] - middle[2];
            const float aLength = std::sqrt(ax * ax + ay * ay + az * az);
            const float bLength = std::sqrt(bx * bx + by * by + bz * bz);
            if (aLength <= 1.0e-6F || bLength <= 1.0e-6F)
            {
                return 180.0F;
            }
            const float cosine = std::clamp(
                (ax * bx + ay * by + az * bz) / (aLength * bLength), -1.0F, 1.0F);
            return std::acos(cosine) * 57.2957795F;
        }
    }

    ProcessedHand LandmarkProcessor::Process(const HandLandmarks& hand,
        const std::chrono::steady_clock::time_point timestamp)
    {
        if (hand.frameSize.width <= 0 || hand.frameSize.height <= 0)
        {
            throw std::invalid_argument("LandmarkProcessor requires a valid frame size.");
        }

        std::array<std::array<float, 3>, 21> filtered{};
        for (std::size_t point = 0; point < hand.points.size(); ++point)
        {
            for (std::size_t coordinate = 0; coordinate < 3; ++coordinate)
            {
                filtered[point][coordinate] = static_cast<float>(
                    filters_[point][coordinate].Filter(hand.points[point][coordinate], timestamp));
            }
        }

        const auto& wrist = filtered[0];
        const float palmSize = Distance3(wrist, filtered[9]);
        if (palmSize <= 1.0e-4F)
        {
            throw std::runtime_error("Detected hand has an invalid wrist-to-middle-MCP palm scale.");
        }

        ProcessedHand processed;
        for (std::size_t point = 0; point < filtered.size(); ++point)
        {
            for (std::size_t coordinate = 0; coordinate < 3; ++coordinate)
            {
                processed.normalizedPoints[point][coordinate] =
                    (filtered[point][coordinate] - wrist[coordinate]) / palmSize;
            }
        }
        processed.imageCenterX = filtered[0][0] / static_cast<float>(hand.frameSize.width);
        processed.imageCenterY = filtered[0][1] / static_cast<float>(hand.frameSize.height);
        processed.detectionConfidence = hand.detectionConfidence;
        processed.presenceConfidence = hand.presenceConfidence;
        processed.handedness = hand.handedness;

        constexpr std::array<std::array<std::size_t, 4>, 4> fingerPoints = {{
            {{5, 6, 7, 8}},
            {{9, 10, 11, 12}},
            {{13, 14, 15, 16}},
            {{17, 18, 19, 20}}
        }};
        processed.curlAnglesDegrees[0] = AngleDegrees(processed.normalizedPoints[2],
            processed.normalizedPoints[3], processed.normalizedPoints[4]);
        for (std::size_t finger = 0; finger < fingerPoints.size(); ++finger)
        {
            const auto& ids = fingerPoints[finger];
            const float curl = AngleDegrees(processed.normalizedPoints[ids[1]],
                processed.normalizedPoints[ids[2]], processed.normalizedPoints[ids[3]]);
            processed.curlAnglesDegrees[finger + 1] = curl;
            const float tipDistance = Distance3(processed.normalizedPoints[0],
                processed.normalizedPoints[ids[3]]);
            processed.fingerExtended[finger] = tipDistance > 1.35F && curl < 65.0F;
            processed.thumbOppositionDistances[finger] = Distance3(
                processed.normalizedPoints[4], processed.normalizedPoints[ids[3]]);
        }
        return processed;
    }

    void LandmarkProcessor::Reset() noexcept
    {
        for (auto& point : filters_)
        {
            for (auto& coordinate : point)
            {
                coordinate.Reset();
            }
        }
    }
}
