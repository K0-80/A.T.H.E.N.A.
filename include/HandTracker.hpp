#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>

namespace handmotioncap
{
    enum class Handedness
    {
        Unknown,
        Left,
        Right
    };

    struct HandLandmarks
    {
        std::array<std::array<float, 3>, 21> points{};
        float detectionConfidence = 0.0F;
        float presenceConfidence = 0.0F;
        Handedness handedness = Handedness::Unknown;
        cv::Size frameSize;
    };

    class HandTracker
    {
    public:
        explicit HandTracker(const std::filesystem::path& modelDirectory);

        std::optional<HandLandmarks> Infer(const cv::Mat& bgrImage, double& inferenceMs);

    private:
        struct Palm
        {
            float score = 0.0F;
            float centerX = 0.0F;
            float centerY = 0.0F;
            float width = 0.0F;
            float height = 0.0F;
            float wristX = 0.0F;
            float wristY = 0.0F;
            float middleMcpX = 0.0F;
            float middleMcpY = 0.0F;
        };

        static std::vector<std::array<float, 2>> CreateAnchors();
        std::vector<Palm> DetectPalms(const cv::Mat& bgrImage);
        std::optional<HandLandmarks> DetectLandmarks(const cv::Mat& bgrImage, const Palm& palm);

        Ort::Env environment_;
        Ort::SessionOptions sessionOptions_;
        std::unique_ptr<Ort::Session> palmSession_;
        std::unique_ptr<Ort::Session> landmarkSession_;
        std::string palmInputName_;
        std::array<std::string, 2> palmOutputNames_;
        std::string landmarkInputName_;
        std::array<std::string, 4> landmarkOutputNames_;
        std::vector<float> palmTensor_;
        std::vector<float> landmarkTensor_;
    };
}
