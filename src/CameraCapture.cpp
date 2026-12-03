#include "CameraCapture.hpp"

#include <opencv2/videoio.hpp>

#include <iostream>
#include <stdexcept>
#include <utility>

namespace handmotioncap
{
    CameraCapture::~CameraCapture()
    {
        Stop();
    }

    void CameraCapture::Start(const int deviceIndex)
    {
        if (running_)
        {
            throw std::logic_error("Camera capture is already running.");
        }
        if (!camera_.open(deviceIndex, cv::CAP_MSMF))
        {
            throw std::runtime_error("Could not open webcam with the Microsoft Media Foundation backend.");
        }

        const auto setProperty = [this](const int property, const double value, const char* name)
        {
            if (!camera_.set(property, value))
            {
                std::cerr << "Warning: webcam/backend did not confirm " << name << ".\n";
            }
        };
        setProperty(cv::CAP_PROP_FOURCC,
            cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), "MJPG");
        setProperty(cv::CAP_PROP_FRAME_WIDTH, 640.0, "640x480 width");
        setProperty(cv::CAP_PROP_FRAME_HEIGHT, 480.0, "640x480 height");
        setProperty(cv::CAP_PROP_FPS, 60.0, "60 FPS");
        setProperty(cv::CAP_PROP_BUFFERSIZE, 1.0, "single-frame camera buffer");

        {
            std::lock_guard lock(errorMutex_);
            error_.clear();
        }
        running_ = true;
        producer_ = std::jthread([this](const std::stop_token stopToken)
        {
            CaptureLoop(stopToken);
        });
    }

    void CameraCapture::Stop()
    {
        if (producer_.joinable())
        {
            producer_.request_stop();
            producer_.join();
        }
        running_ = false;
        camera_.release();
    }

    bool CameraCapture::TryGetLatest(std::uint64_t& lastSequence, CapturedFrame& frame)
    {
        {
            std::lock_guard lock(errorMutex_);
            if (!error_.empty())
            {
                throw std::runtime_error(error_);
            }
        }

        std::lock_guard lock(slotMutex_);
        if (publishedSlot_ < 0 || slots_[publishedSlot_].sequence <= lastSequence)
        {
            return false;
        }
        frame = slots_[publishedSlot_];
        lastSequence = frame.sequence;
        return true;
    }

    bool CameraCapture::IsRunning() const noexcept
    {
        return running_;
    }

    void CameraCapture::SetError(std::string message)
    {
        {
            std::lock_guard lock(errorMutex_);
            error_ = std::move(message);
        }
        running_ = false;
    }

    void CameraCapture::CaptureLoop(const std::stop_token stopToken)
    {
        int consecutiveFailures = 0;
        while (!stopToken.stop_requested())
        {
            cv::Mat image;
            const auto captureStartedAt = std::chrono::steady_clock::now();
            if (!camera_.read(image) || image.empty())
            {
                if (++consecutiveFailures >= 30)
                {
                    SetError("Webcam failed to provide 30 consecutive frames.");
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            consecutiveFailures = 0;

            CapturedFrame captured;
            captured.image = image.clone();
            captured.captureStartedAt = captureStartedAt;
            captured.capturedAt = std::chrono::steady_clock::now();
            captured.captureMs = std::chrono::duration<double, std::milli>(
                captured.capturedAt - captureStartedAt).count();

            std::lock_guard lock(slotMutex_);
            const int nextSlot = publishedSlot_ == 0 ? 1 : 0;
            captured.sequence = nextSequence_++;
            slots_[nextSlot] = std::move(captured);
            publishedSlot_ = nextSlot;
        }
        running_ = false;
    }
}
