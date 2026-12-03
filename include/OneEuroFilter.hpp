#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <optional>

namespace handmotioncap
{
    class OneEuroFilter
    {
    public:
        explicit OneEuroFilter(const double minCutoff = 1.0,
            const double beta = 0.02, const double derivativeCutoff = 1.0)
            : minCutoff_(minCutoff), beta_(beta), derivativeCutoff_(derivativeCutoff)
        {
        }

        double Filter(const double value, const std::chrono::steady_clock::time_point time)
        {
            if (!lastTime_)
            {
                lastTime_ = time;
                lastRaw_ = value;
                lastFiltered_ = value;
                lastDerivative_ = 0.0;
                return value;
            }

            const double elapsed = std::chrono::duration<double>(time - *lastTime_).count();
            if (elapsed <= 0.0)
            {
                return lastFiltered_;
            }

            const double derivative = (value - lastRaw_) / elapsed;
            lastDerivative_ = LowPass(derivative, lastDerivative_,
                Alpha(derivativeCutoff_, elapsed));
            const double cutoff = minCutoff_ + beta_ * std::abs(lastDerivative_);
            lastFiltered_ = LowPass(value, lastFiltered_, Alpha(cutoff, elapsed));
            lastRaw_ = value;
            lastTime_ = time;
            return lastFiltered_;
        }

        void Reset() noexcept
        {
            lastTime_.reset();
        }

    private:
        static double Alpha(const double cutoff, const double elapsed)
        {
            const double tau = 1.0 / (2.0 * std::numbers::pi_v<double> * cutoff);
            return 1.0 / (1.0 + tau / elapsed);
        }

        static double LowPass(const double value, const double previous, const double alpha)
        {
            return alpha * value + (1.0 - alpha) * previous;
        }

        double minCutoff_;
        double beta_;
        double derivativeCutoff_;
        std::optional<std::chrono::steady_clock::time_point> lastTime_;
        double lastRaw_ = 0.0;
        double lastFiltered_ = 0.0;
        double lastDerivative_ = 0.0;
    };
}
