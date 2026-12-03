#include "AppPaths.hpp"
#include "CameraCapture.hpp"
#include "GestureClassifier.hpp"
#include "HandTracker.hpp"
#include "LandmarkProcessor.hpp"

#include <Windows.h>
#include <conio.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace
{
    constexpr std::array<std::pair<int, int>, 21> HandConnections = {{
        {0, 1}, {1, 2}, {2, 3}, {3, 4},
        {0, 5}, {5, 6}, {6, 7}, {7, 8},
        {5, 9}, {9, 10}, {10, 11}, {11, 12},
        {9, 13}, {13, 14}, {14, 15}, {15, 16},
        {13, 17}, {17, 18}, {18, 19}, {19, 20},
        {0, 17}
    }};

    bool ParsePreviewFlag(const int argc, char** argv)
    {
        bool preview = false;
        for (int index = 1; index < argc; ++index)
        {
            if (std::string_view(argv[index]) == "--preview")
            {
                preview = true;
            }
            else
            {
                throw std::invalid_argument(std::string("Unknown argument: ") + argv[index]);
            }
        }
        return preview;
    }

    void DrawHand(cv::Mat& image, const handmotioncap::HandLandmarks& hand)
    {
        for (const auto& [start, end] : HandConnections)
        {
            const auto& a = hand.points[static_cast<std::size_t>(start)];
            const auto& b = hand.points[static_cast<std::size_t>(end)];
            cv::line(image, cv::Point(cvRound(a[0]), cvRound(a[1])),
                cv::Point(cvRound(b[0]), cvRound(b[1])), cv::Scalar(70, 220, 100), 2);
        }
        for (const auto& point : hand.points)
        {
            cv::circle(image, cv::Point(cvRound(point[0]), cvRound(point[1])),
                3, cv::Scalar(30, 80, 255), cv::FILLED);
        }
    }

    const char* HandednessName(const handmotioncap::Handedness hand)
    {
        switch (hand)
        {
        case handmotioncap::Handedness::Left: return "LEFT";
        case handmotioncap::Handedness::Right: return "RIGHT";
        case handmotioncap::Handedness::Unknown: return "UNKNOWN";
        }
        return "UNKNOWN";
    }
}

int main(const int argc, char** argv)
{
    try
    {
        const bool preview = ParsePreviewFlag(argc, argv);
        handmotioncap::HandTracker tracker(handmotioncap::ModelDirectory());
        handmotioncap::CameraCapture camera;
        handmotioncap::LandmarkProcessor processor;
        handmotioncap::GestureClassifier classifier;
        classifier.onGestureDetected = [](const handmotioncap::GestureEvent& event)
        {
            std::cout << std::fixed << std::setprecision(1)
                << event.name
                << "  confidence=" << std::setprecision(2) << event.confidence
                << "  hand=" << HandednessName(event.hand)
                << std::setprecision(1)
                << "  capture_ms=" << event.capture_ms
                << "  inference_ms=" << event.inference_ms
                << "  total_ms=" << event.total_ms << '\n';
        };

        camera.Start();
        std::cout << "HandMotionCap started. Press Q to quit"
            << (preview ? " (or close the preview window)." : ".") << '\n';

        std::uint64_t lastSequence = 0;
        for (;;)
        {
            handmotioncap::CapturedFrame frame;
            if (!camera.TryGetLatest(lastSequence, frame))
            {
                if (!camera.IsRunning())
                {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            double inferenceMs = 0.0;
            const auto rawHand = tracker.Infer(frame.image, inferenceMs);
            std::optional<handmotioncap::ProcessedHand> processedHand;
            if (rawHand)
            {
                processedHand = processor.Process(*rawHand, frame.capturedAt);
            }
            else
            {
                processor.Reset();
            }
            classifier.Update(processedHand, frame.captureStartedAt, frame.captureMs, inferenceMs);

            if (preview)
            {
                cv::Mat display = frame.image.clone();
                if (rawHand)
                {
                    DrawHand(display, *rawHand);
                }
                cv::imshow("HandMotionCap - debug preview", display);
                const int key = cv::waitKey(1);
                if (key == 27 || key == 'q' || key == 'Q' ||
                    cv::getWindowProperty("HandMotionCap - debug preview", cv::WND_PROP_VISIBLE) < 1.0)
                {
                    break;
                }
            }
            if (_kbhit() != 0)
            {
                const int key = _getch();
                if (key == 'q' || key == 'Q' || key == 27)
                {
                    break;
                }
            }
        }

        camera.Stop();
        if (preview)
        {
            cv::destroyAllWindows();
        }
        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "HandMotionCap error: " << exception.what() << '\n';
        return 1;
    }
}
