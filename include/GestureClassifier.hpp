#pragma once

#include "HandTracker.hpp"
#include "LandmarkProcessor.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>

namespace handmotioncap
{
    enum class GestureId
    {
        ZERO_FIST,
        ONE_INDEX,
        TWO_PEACE,
        TWO_CLOSED,
        THREE_W,
        THREE_OK,
        FOUR_FINGERS,
        FIVE_OPEN_PALM,
        THUMB_UP,
        THUMB_DOWN,
        THUMB_LEFT,
        THUMB_RIGHT,
        POINT_UP,
        POINT_LEFT,
        POINT_RIGHT,
        PINCH_INDEX,
        PINCH_MIDDLE,
        PINCH_RING,
        PINCH_PINKY,
        CLAW_GRAB,
        ROCK_HORNS,
        LOVE_SIGN,
        HANG_LOOSE,
        L_SHAPE,
        VULCAN_SALUTE,
        SWIPE_LEFT,
        SWIPE_RIGHT,
        SWIPE_UP,
        SWIPE_DOWN,
        FLICK_INDEX_LEFT,
        FLICK_INDEX_RIGHT,
        SNAP_FINGERS,
        PINCH_RELEASE,
        WAVE,
        NONE
    };

    struct GestureEvent
    {
        GestureId id = GestureId::NONE;
        std::string name = "NONE";
        float confidence = 0.0F;
        double latency_ms = 0.0;
        Handedness hand = Handedness::Unknown;
        double capture_ms = 0.0;
        double inference_ms = 0.0;
        double total_ms = 0.0;
    };

    const char* GestureName(GestureId id) noexcept;

    class GestureClassifier
    {
    public:
        std::function<void(const GestureEvent&)> onGestureDetected;

        void Update(const std::optional<ProcessedHand>& hand,
            std::chrono::steady_clock::time_point frameStartedAt,
            double captureMs, double inferenceMs);
        GestureId StableGesture() const noexcept;

    private:
        struct MotionSample
        {
            std::chrono::steady_clock::time_point time;
            float x = 0.0F;
            float y = 0.0F;
            bool openPalm = false;
        };

        struct Candidate
        {
            GestureId id = GestureId::NONE;
            float confidence = 0.0F;
        };

        Candidate ClassifyStatic(const ProcessedHand& hand) const;
        Candidate ClassifyDynamic(std::chrono::steady_clock::time_point now) const;
        void AddMotionSample(const ProcessedHand& hand,
            std::chrono::steady_clock::time_point now);
        void ClearMotionHistory() noexcept;
        void Commit(GestureId id, float confidence, Handedness hand,
            std::chrono::steady_clock::time_point frameStartedAt,
            double captureMs, double inferenceMs);

        static constexpr std::size_t MotionCapacity = 10;
        std::array<MotionSample, MotionCapacity> motion_{};
        std::size_t motionNext_ = 0;
        std::size_t motionCount_ = 0;
        GestureId stableGesture_ = GestureId::NONE;
        GestureId pendingGesture_ = GestureId::NONE;
        std::size_t pendingFrames_ = 0;
        float pendingConfidence_ = 0.0F;
        std::chrono::steady_clock::time_point cooldownUntil_{};
    };
}
