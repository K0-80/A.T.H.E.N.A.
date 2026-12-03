#pragma once

#include <opencv2/videoio.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace handmotioncap
{
    struct CapturedFrame
    {
        cv::Mat image;
        std::chrono::steady_clock::time_point captureStartedAt;
        std::chrono::steady_clock::time_point capturedAt;
        double captureMs = 0.0;
        std::uint64_t sequence = 0;
    };

    class CameraCapture
    {
    public:
        CameraCapture() = default;
        ~CameraCapture();

        CameraCapture(const CameraCapture&) = delete;
        CameraCapture& operator=(const CameraCapture&) = delete;

        void Start(int deviceIndex = 0);
        void Stop();
        bool TryGetLatest(std::uint64_t& lastSequence, CapturedFrame& frame);
        bool IsRunning() const noexcept;

    private:
        void CaptureLoop(std::stop_token stopToken);
        void SetError(std::string message);

        cv::VideoCapture camera_;
        std::jthread producer_;
        std::array<CapturedFrame, 2> slots_;
        mutable std::mutex slotMutex_;
        int publishedSlot_ = -1;
        std::uint64_t nextSequence_ = 1;
        std::atomic<bool> running_ = false;
        mutable std::mutex errorMutex_;
        std::string error_;
    };
}
