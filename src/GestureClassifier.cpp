#include "GestureClassifier.hpp"

#include <algorithm>
#include <cmath>

namespace handmotioncap
{
    namespace
    {
        constexpr std::size_t IndexFinger = 0;
        constexpr std::size_t MiddleFinger = 1;
        constexpr std::size_t RingFinger = 2;
        constexpr std::size_t PinkyFinger = 3;
        constexpr auto DynamicCooldown = std::chrono::milliseconds(400);

        bool IsCurled(const ProcessedHand& hand, const std::size_t finger)
        {
            return !hand.fingerExtended[finger];
        }
    }

    const char* GestureName(const GestureId id) noexcept
    {
        switch (id)
        {
        case GestureId::ZERO_FIST: return "ZERO_FIST";
        case GestureId::ONE_INDEX: return "ONE_INDEX";
        case GestureId::TWO_PEACE: return "TWO_PEACE";
        case GestureId::TWO_CLOSED: return "TWO_CLOSED";
        case GestureId::THREE_W: return "THREE_W";
        case GestureId::THREE_OK: return "THREE_OK";
        case GestureId::FOUR_FINGERS: return "FOUR_FINGERS";
        case GestureId::FIVE_OPEN_PALM: return "FIVE_OPEN_PALM";
        case GestureId::THUMB_UP: return "THUMB_UP";
        case GestureId::THUMB_DOWN: return "THUMB_DOWN";
        case GestureId::THUMB_LEFT: return "THUMB_LEFT";
        case GestureId::THUMB_RIGHT: return "THUMB_RIGHT";
        case GestureId::POINT_UP: return "POINT_UP";
        case GestureId::POINT_LEFT: return "POINT_LEFT";
        case GestureId::POINT_RIGHT: return "POINT_RIGHT";
        case GestureId::PINCH_INDEX: return "PINCH_INDEX";
        case GestureId::PINCH_MIDDLE: return "PINCH_MIDDLE";
        case GestureId::PINCH_RING: return "PINCH_RING";
        case GestureId::PINCH_PINKY: return "PINCH_PINKY";
        case GestureId::CLAW_GRAB: return "CLAW_GRAB";
        case GestureId::ROCK_HORNS: return "ROCK_HORNS";
        case GestureId::LOVE_SIGN: return "LOVE_SIGN";
        case GestureId::HANG_LOOSE: return "HANG_LOOSE";
        case GestureId::L_SHAPE: return "L_SHAPE";
        case GestureId::VULCAN_SALUTE: return "VULCAN_SALUTE";
        case GestureId::SWIPE_LEFT: return "SWIPE_LEFT";
        case GestureId::SWIPE_RIGHT: return "SWIPE_RIGHT";
        case GestureId::SWIPE_UP: return "SWIPE_UP";
        case GestureId::SWIPE_DOWN: return "SWIPE_DOWN";
        case GestureId::FLICK_INDEX_LEFT: return "FLICK_INDEX_LEFT";
        case GestureId::FLICK_INDEX_RIGHT: return "FLICK_INDEX_RIGHT";
        case GestureId::SNAP_FINGERS: return "SNAP_FINGERS";
        case GestureId::PINCH_RELEASE: return "PINCH_RELEASE";
        case GestureId::WAVE: return "WAVE";
        case GestureId::NONE: return "NONE";
        }
        return "NONE";
    }

    GestureClassifier::Candidate GestureClassifier::ClassifyStatic(const ProcessedHand& hand) const
    {
        const bool index = hand.fingerExtended[IndexFinger];
        const bool middle = hand.fingerExtended[MiddleFinger];
        const bool ring = hand.fingerExtended[RingFinger];
        const bool pinky = hand.fingerExtended[PinkyFinger];
        const bool allCurled = IsCurled(hand, IndexFinger) && IsCurled(hand, MiddleFinger) &&
            IsCurled(hand, RingFinger) && IsCurled(hand, PinkyFinger);

        if (hand.thumbOppositionDistances[IndexFinger] < 0.24F)
        {
            return { GestureId::PINCH_INDEX, 0.90F };
        }
        if (allCurled && hand.normalizedPoints[4][1] < hand.normalizedPoints[2][1] - 0.35F)
        {
            return { GestureId::THUMB_UP, 0.82F };
        }
        if (index && middle && ring && pinky)
        {
            return { GestureId::FIVE_OPEN_PALM, 0.92F };
        }
        if (index && middle && !ring && !pinky)
        {
            return { GestureId::TWO_PEACE, 0.88F };
        }
        if (index && !middle && !ring && !pinky)
        {
            return { GestureId::ONE_INDEX, 0.86F };
        }
        if (allCurled)
        {
            return { GestureId::ZERO_FIST, 0.82F };
        }
        return { GestureId::NONE, 0.35F };
    }

    void GestureClassifier::AddMotionSample(const ProcessedHand& hand,
        const std::chrono::steady_clock::time_point now)
    {
        const float palmX = hand.imageCenterX;
        const float palmY = hand.imageCenterY;
        const bool openPalm = std::all_of(hand.fingerExtended.begin(),
            hand.fingerExtended.end(), [](const bool extended) { return extended; });
        motion_[motionNext_] = MotionSample{ now, palmX, palmY, openPalm };
        motionNext_ = (motionNext_ + 1) % MotionCapacity;
        motionCount_ = std::min(motionCount_ + 1, MotionCapacity);
    }

    void GestureClassifier::ClearMotionHistory() noexcept
    {
        motionCount_ = 0;
        motionNext_ = 0;
    }

    GestureClassifier::Candidate GestureClassifier::ClassifyDynamic(
        const std::chrono::steady_clock::time_point now) const
    {
        if (motionCount_ < 4)
        {
            return {};
        }
        const std::size_t oldest = (motionNext_ + MotionCapacity - motionCount_) % MotionCapacity;
        const MotionSample& first = motion_[oldest];
        const MotionSample& last = motion_[(motionNext_ + MotionCapacity - 1) % MotionCapacity];
        const double duration = std::chrono::duration<double>(last.time - first.time).count();
        if (duration < 0.045 || duration > 0.30 ||
            std::chrono::duration<double>(now - last.time).count() > 0.10)
        {
            return {};
        }

        const float dx = last.x - first.x;
        const float dy = last.y - first.y;
        const float velocityX = dx / static_cast<float>(duration);
        const float velocityY = dy / static_cast<float>(duration);
        if (std::abs(dx) >= 0.20F && std::abs(velocityX) >= 0.6F &&
            std::abs(dx) > std::abs(dy) * 1.25F)
        {
            const float confidence = std::clamp(0.65F + std::abs(dx) * 0.5F +
                std::abs(velocityX) * 0.02F, 0.65F, 0.96F);
            return { dx < 0.0F ? GestureId::SWIPE_LEFT : GestureId::SWIPE_RIGHT, confidence };
        }
        if (std::abs(dy) >= 0.20F && std::abs(velocityY) >= 0.6F &&
            std::abs(dy) > std::abs(dx) * 1.25F)
        {
            const float confidence = std::clamp(0.65F + std::abs(dy) * 0.5F +
                std::abs(velocityY) * 0.02F, 0.65F, 0.96F);
            return { dy < 0.0F ? GestureId::SWIPE_UP : GestureId::SWIPE_DOWN, confidence };
        }

        float minX = first.x;
        float maxX = first.x;
        int reversals = 0;
        int previousDirection = 0;
        bool allOpen = true;
        float previousX = first.x;
        for (std::size_t offset = 0; offset < motionCount_; ++offset)
        {
            const MotionSample& sample = motion_[(oldest + offset) % MotionCapacity];
            minX = std::min(minX, sample.x);
            maxX = std::max(maxX, sample.x);
            allOpen = allOpen && sample.openPalm;
            if (offset > 0)
            {
                const float delta = sample.x - previousX;
                const int direction = delta > 0.012F ? 1 : (delta < -0.012F ? -1 : 0);
                if (direction != 0 && previousDirection != 0 && direction != previousDirection)
                {
                    ++reversals;
                }
                if (direction != 0)
                {
                    previousDirection = direction;
                }
            }
            previousX = sample.x;
        }
        if (allOpen && reversals >= 2 && maxX - minX >= 0.12F)
        {
            return { GestureId::WAVE, 0.82F };
        }
        return {};
    }

    void GestureClassifier::Commit(const GestureId id, const float confidence,
        const Handedness hand, const std::chrono::steady_clock::time_point frameStartedAt,
        const double captureMs, const double inferenceMs)
    {
        if (stableGesture_ == id)
        {
            return;
        }
        stableGesture_ = id;
        if (!onGestureDetected)
        {
            return;
        }

        const double totalMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - frameStartedAt).count();
        GestureEvent event;
        event.id = id;
        event.name = GestureName(id);
        event.confidence = confidence;
        event.latency_ms = totalMs;
        event.hand = hand;
        event.capture_ms = captureMs;
        event.inference_ms = inferenceMs;
        event.total_ms = totalMs;
        onGestureDetected(event);
    }

    void GestureClassifier::Update(const std::optional<ProcessedHand>& hand,
        const std::chrono::steady_clock::time_point frameStartedAt,
        const double captureMs, const double inferenceMs)
    {
        const auto now = std::chrono::steady_clock::now();
        Candidate candidate;
        Handedness handedness = Handedness::Unknown;
        if (hand)
        {
            handedness = hand->handedness;
            AddMotionSample(*hand, now);
            if (now < cooldownUntil_)
            {
                candidate = { GestureId::NONE, 0.35F };
            }
            else
            {
                candidate = ClassifyDynamic(now);
                if (candidate.id != GestureId::NONE)
                {
                    Commit(candidate.id, candidate.confidence, handedness,
                        frameStartedAt, captureMs, inferenceMs);
                    cooldownUntil_ = now + DynamicCooldown;
                    pendingGesture_ = GestureId::NONE;
                    pendingFrames_ = 0;
                    return;
                }
                candidate = ClassifyStatic(*hand);
            }
        }
        else
        {
            ClearMotionHistory();
            candidate = { GestureId::NONE, 0.35F };
        }

        if (candidate.id == stableGesture_)
        {
            pendingGesture_ = GestureId::NONE;
            pendingFrames_ = 0;
            return;
        }
        if (candidate.id != pendingGesture_)
        {
            pendingGesture_ = candidate.id;
            pendingFrames_ = 1;
            pendingConfidence_ = candidate.confidence;
        }
        else
        {
            ++pendingFrames_;
            pendingConfidence_ = std::min(pendingConfidence_, candidate.confidence);
        }
        if (pendingFrames_ >= 3)
        {
            Commit(pendingGesture_, pendingConfidence_, handedness,
                frameStartedAt, captureMs, inferenceMs);
            pendingGesture_ = GestureId::NONE;
            pendingFrames_ = 0;
        }
    }

    GestureId GestureClassifier::StableGesture() const noexcept
    {
        return stableGesture_;
    }
}
