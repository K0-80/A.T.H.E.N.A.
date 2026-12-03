#include "HandTracker.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace handmotioncap
{
    namespace
    {
        constexpr int PalmInputSize = 192;
        constexpr int LandmarkInputSize = 224;
        constexpr std::size_t PalmAnchorCount = 2016;
        constexpr float PalmThreshold = 0.5F;
        constexpr float PresenceThreshold = 0.5F;

        struct PalmCandidate
        {
            float values[9]{};
        };

        float Sigmoid(const float value)
        {
            if (value >= 0.0F)
            {
                const float expValue = std::exp(-value);
                return 1.0F / (1.0F + expValue);
            }
            const float expValue = std::exp(value);
            return expValue / (1.0F + expValue);
        }

        float IoU(const PalmCandidate& left, const PalmCandidate& right)
        {
            const float leftX1 = left.values[1] - left.values[3] * 0.5F;
            const float leftY1 = left.values[2] - left.values[4] * 0.5F;
            const float leftX2 = left.values[1] + left.values[3] * 0.5F;
            const float leftY2 = left.values[2] + left.values[4] * 0.5F;
            const float rightX1 = right.values[1] - right.values[3] * 0.5F;
            const float rightY1 = right.values[2] - right.values[4] * 0.5F;
            const float rightX2 = right.values[1] + right.values[3] * 0.5F;
            const float rightY2 = right.values[2] + right.values[4] * 0.5F;
            const float intersection = std::max(0.0F, std::min(leftX2, rightX2) -
                std::max(leftX1, rightX1)) *
                std::max(0.0F, std::min(leftY2, rightY2) - std::max(leftY1, rightY1));
            const float leftArea = (leftX2 - leftX1) * (leftY2 - leftY1);
            const float rightArea = (rightX2 - rightX1) * (rightY2 - rightY1);
            return intersection / std::max(leftArea + rightArea - intersection, 1.0e-8F);
        }

        cv::Matx23f InvertAffine(const cv::Matx23f& matrix)
        {
            cv::Mat source(2, 3, CV_32F, const_cast<float*>(matrix.val));
            cv::Mat inverse;
            cv::invertAffineTransform(source, inverse);
            return cv::Matx23f(inverse.at<float>(0, 0), inverse.at<float>(0, 1),
                inverse.at<float>(0, 2), inverse.at<float>(1, 0),
                inverse.at<float>(1, 1), inverse.at<float>(1, 2));
        }

        void FillRgbTensor(const cv::Mat& image, std::vector<float>& tensor)
        {
            const std::size_t expectedSize = static_cast<std::size_t>(3 * image.rows * image.cols);
            if (tensor.size() != expectedSize)
            {
                tensor.resize(expectedSize);
            }
            const std::size_t planeSize = static_cast<std::size_t>(image.rows * image.cols);
            for (int y = 0; y < image.rows; ++y)
            {
                const auto* row = image.ptr<cv::Vec3b>(y);
                for (int x = 0; x < image.cols; ++x)
                {
                    const std::size_t offset = static_cast<std::size_t>(y * image.cols + x);
                    tensor[offset] = static_cast<float>(row[x][2]) / 255.0F;
                    tensor[planeSize + offset] = static_cast<float>(row[x][1]) / 255.0F;
                    tensor[2 * planeSize + offset] = static_cast<float>(row[x][0]) / 255.0F;
                }
            }
        }

        void RequireTensorShape(const Ort::Value& tensor, const std::vector<std::int64_t>& expected,
            const char* description)
        {
            const auto shape = tensor.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != expected.size())
            {
                throw std::runtime_error(std::string("Unexpected ONNX tensor rank for ") + description + ".");
            }
            for (std::size_t index = 0; index < shape.size(); ++index)
            {
                if (shape[index] > 0 && expected[index] > 0 && shape[index] != expected[index])
                {
                    throw std::runtime_error(std::string("Unexpected ONNX tensor shape for ") + description + ".");
                }
            }
        }
    }

    HandTracker::HandTracker(const std::filesystem::path& modelDirectory)
        : environment_(ORT_LOGGING_LEVEL_WARNING, "HandMotionCap")
    {
        const auto palmPath = modelDirectory / L"palm_detection_full_Nx3x192x192.onnx";
        const auto landmarkPath = modelDirectory / L"hand_landmark_full_Nx3x224x224.onnx";
        if (!std::filesystem::exists(palmPath) || !std::filesystem::exists(landmarkPath))
        {
            throw std::runtime_error("ONNX models are missing. Run scripts\\Download-Models.ps1 from the source tree, then rebuild.");
        }

        sessionOptions_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        sessionOptions_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        sessionOptions_.SetIntraOpNumThreads(2);
        sessionOptions_.SetInterOpNumThreads(1);
        palmSession_ = std::make_unique<Ort::Session>(environment_, palmPath.c_str(), sessionOptions_);
        landmarkSession_ = std::make_unique<Ort::Session>(environment_, landmarkPath.c_str(), sessionOptions_);

        if (palmSession_->GetInputCount() != 1 || palmSession_->GetOutputCount() != 2 ||
            landmarkSession_->GetInputCount() != 1 || landmarkSession_->GetOutputCount() != 4)
        {
            throw std::runtime_error("ONNX model tensor interface does not match the supported MediaPipe hand models.");
        }

        Ort::AllocatorWithDefaultOptions allocator;
        auto palmInputName = palmSession_->GetInputNameAllocated(0, allocator);
        palmInputName_ = palmInputName.get();
        for (std::size_t index = 0; index < palmOutputNames_.size(); ++index)
        {
            auto name = palmSession_->GetOutputNameAllocated(index, allocator);
            palmOutputNames_[index] = name.get();
        }
        auto landmarkInputName = landmarkSession_->GetInputNameAllocated(0, allocator);
        landmarkInputName_ = landmarkInputName.get();
        for (std::size_t index = 0; index < landmarkOutputNames_.size(); ++index)
        {
            auto name = landmarkSession_->GetOutputNameAllocated(index, allocator);
            landmarkOutputNames_[index] = name.get();
        }
        palmTensor_.resize(static_cast<std::size_t>(3 * PalmInputSize * PalmInputSize));
        landmarkTensor_.resize(static_cast<std::size_t>(3 * LandmarkInputSize * LandmarkInputSize));
    }

    std::vector<std::array<float, 2>> HandTracker::CreateAnchors()
    {
        std::vector<std::array<float, 2>> anchors;
        anchors.reserve(PalmAnchorCount);
        constexpr int strides[] = { 8, 16, 16, 16 };
        for (std::size_t layer = 0; layer < std::size(strides);)
        {
            std::size_t last = layer;
            while (last < std::size(strides) && strides[last] == strides[layer])
            {
                ++last;
            }
            const std::size_t repeats = 2 * (last - layer);
            const int cells = PalmInputSize / strides[layer];
            for (int y = 0; y < cells; ++y)
            {
                for (int x = 0; x < cells; ++x)
                {
                    for (std::size_t repeat = 0; repeat < repeats; ++repeat)
                    {
                        anchors.push_back({ (static_cast<float>(x) + 0.5F) / cells,
                            (static_cast<float>(y) + 0.5F) / cells });
                    }
                }
            }
            layer = last;
        }
        if (anchors.size() != PalmAnchorCount)
        {
            throw std::logic_error("Palm anchor generation produced an invalid anchor count.");
        }
        return anchors;
    }

    std::vector<HandTracker::Palm> HandTracker::DetectPalms(const cv::Mat& bgrImage)
    {
        const float scale = static_cast<float>(PalmInputSize) /
            static_cast<float>(std::max(bgrImage.rows, bgrImage.cols));
        const float padX = (PalmInputSize - bgrImage.cols * scale) * 0.5F;
        const float padY = (PalmInputSize - bgrImage.rows * scale) * 0.5F;
        const cv::Matx23f transform(scale, 0.0F, padX, 0.0F, scale, padY);
        cv::Mat letterboxed;
        cv::warpAffine(bgrImage, letterboxed, transform,
            cv::Size(PalmInputSize, PalmInputSize), cv::INTER_LINEAR,
            cv::BORDER_CONSTANT, cv::Scalar());
        FillRgbTensor(letterboxed, palmTensor_);

        const std::array<std::int64_t, 4> shape = { 1, 3, PalmInputSize, PalmInputSize };
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor<float>(memory, palmTensor_.data(), palmTensor_.size(),
            shape.data(), shape.size());
        const char* inputNames[] = { palmInputName_.c_str() };
        const char* outputNames[] = { palmOutputNames_[0].c_str(), palmOutputNames_[1].c_str() };
        auto outputs = palmSession_->Run(Ort::RunOptions{ nullptr }, inputNames, &input, 1,
            outputNames, palmOutputNames_.size());
        RequireTensorShape(outputs[0], { 1, static_cast<std::int64_t>(PalmAnchorCount), 18 }, "palm regressors");
        RequireTensorShape(outputs[1], { 1, static_cast<std::int64_t>(PalmAnchorCount), 1 }, "palm scores");

        const float* regressors = outputs[0].GetTensorData<float>();
        const float* rawScores = outputs[1].GetTensorData<float>();
        static const auto anchors = CreateAnchors();
        std::vector<PalmCandidate> candidates;
        candidates.reserve(128);

        for (std::size_t index = 0; index < PalmAnchorCount; ++index)
        {
            const float score = Sigmoid(rawScores[index]);
            if (score < PalmThreshold)
            {
                continue;
            }
            const float* reg = regressors + index * 18;
            const auto& anchor = anchors[index];
            PalmCandidate candidate;
            candidate.values[0] = score;
            candidate.values[1] = reg[0] / PalmInputSize + anchor[0];
            candidate.values[2] = reg[1] / PalmInputSize + anchor[1];
            candidate.values[3] = reg[2] / PalmInputSize;
            candidate.values[4] = reg[3] / PalmInputSize;
            candidate.values[5] = reg[4] / PalmInputSize + anchor[0];
            candidate.values[6] = reg[5] / PalmInputSize + anchor[1];
            candidate.values[7] = reg[8] / PalmInputSize + anchor[0];
            candidate.values[8] = reg[9] / PalmInputSize + anchor[1];
            candidates.push_back(candidate);
        }

        std::sort(candidates.begin(), candidates.end(),
            [](const PalmCandidate& left, const PalmCandidate& right)
            {
                return left.values[0] > right.values[0];
            });

        std::vector<PalmCandidate> palms;
        while (!candidates.empty() && palms.size() < 4)
        {
            const PalmCandidate top = candidates.front();
            PalmCandidate blended = top;
            float weightSum = 0.0F;
            std::vector<PalmCandidate> remaining;
            remaining.reserve(candidates.size());
            for (const auto& candidate : candidates)
            {
                if (IoU(top, candidate) > 0.3F)
                {
                    const float weight = candidate.values[0];
                    weightSum += weight;
                    for (std::size_t value = 1; value < std::size(blended.values); ++value)
                    {
                        blended.values[value] += (candidate.values[value] - top.values[value]) * weight;
                    }
                }
                else
                {
                    remaining.push_back(candidate);
                }
            }
            if (weightSum > 0.0F)
            {
                for (std::size_t value = 1; value < std::size(blended.values); ++value)
                {
                    blended.values[value] = top.values[value] +
                        (blended.values[value] - top.values[value]) / weightSum;
                }
            }
            palms.push_back(blended);
            candidates = std::move(remaining);
        }

        std::vector<Palm> result;
        result.reserve(palms.size());
        for (const auto& row : palms)
        {
            const auto unletterboxX = [scale, padX](const float x)
            {
                return (x * PalmInputSize - padX) / scale;
            };
            const auto unletterboxY = [scale, padY](const float y)
            {
                return (y * PalmInputSize - padY) / scale;
            };
            Palm palm;
            palm.score = row.values[0];
            palm.centerX = unletterboxX(row.values[1]);
            palm.centerY = unletterboxY(row.values[2]);
            palm.width = std::max(row.values[3], row.values[4]) * PalmInputSize / scale;
            palm.height = palm.width;
            palm.wristX = unletterboxX(row.values[5]);
            palm.wristY = unletterboxY(row.values[6]);
            palm.middleMcpX = unletterboxX(row.values[7]);
            palm.middleMcpY = unletterboxY(row.values[8]);
            result.push_back(palm);
        }
        return result;
    }

    std::optional<HandLandmarks> HandTracker::DetectLandmarks(const cv::Mat& bgrImage, const Palm& palm)
    {
        const float directionX = palm.middleMcpX - palm.wristX;
        const float directionY = palm.middleMcpY - palm.wristY;
        const float directionLength = std::hypot(directionX, directionY);
        const float unitX = directionLength > 0.0F ? directionX / directionLength : 0.0F;
        const float unitY = directionLength > 0.0F ? directionY / directionLength : -1.0F;
        const float centerX = palm.centerX + 0.5F * palm.width * unitX;
        const float centerY = palm.centerY + 0.5F * palm.width * unitY;
        const float angle = std::atan2(unitY, unitX) * 180.0F /
            std::numbers::pi_v<float> + 90.0F;
        const float roiSide = palm.width * 2.6F;
        if (roiSide < 1.0F)
        {
            return std::nullopt;
        }

        cv::Mat rotation = cv::getRotationMatrix2D(cv::Point2f(centerX, centerY), angle,
            LandmarkInputSize / roiSide);
        rotation.at<double>(0, 2) += LandmarkInputSize * 0.5 - centerX;
        rotation.at<double>(1, 2) += LandmarkInputSize * 0.5 - centerY;
        cv::Mat crop;
        cv::warpAffine(bgrImage, crop, rotation, cv::Size(LandmarkInputSize, LandmarkInputSize),
            cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar());

        cv::Matx23f forward(
            static_cast<float>(rotation.at<double>(0, 0)),
            static_cast<float>(rotation.at<double>(0, 1)),
            static_cast<float>(rotation.at<double>(0, 2)),
            static_cast<float>(rotation.at<double>(1, 0)),
            static_cast<float>(rotation.at<double>(1, 1)),
            static_cast<float>(rotation.at<double>(1, 2)));
        const cv::Matx23f inverse = InvertAffine(forward);
        FillRgbTensor(crop, landmarkTensor_);
        const std::array<std::int64_t, 4> inputShape = { 1, 3, LandmarkInputSize, LandmarkInputSize };
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor<float>(memory, landmarkTensor_.data(), landmarkTensor_.size(),
            inputShape.data(), inputShape.size());
        const char* inputNames[] = { landmarkInputName_.c_str() };
        const char* outputNames[] = {
            landmarkOutputNames_[0].c_str(),
            landmarkOutputNames_[1].c_str(),
            landmarkOutputNames_[2].c_str(),
            landmarkOutputNames_[3].c_str()
        };
        auto outputs = landmarkSession_->Run(Ort::RunOptions{ nullptr }, inputNames, &input, 1,
            outputNames, landmarkOutputNames_.size());
        RequireTensorShape(outputs[0], { 1, 63 }, "hand screen landmarks");
        RequireTensorShape(outputs[1], { 1, 1 }, "hand presence");
        RequireTensorShape(outputs[2], { 1, 1 }, "handedness");
        RequireTensorShape(outputs[3], { 1, 63 }, "hand world landmarks");

        const float presence = outputs[1].GetTensorData<float>()[0];
        if (presence < PresenceThreshold)
        {
            return std::nullopt;
        }
        const float* screen = outputs[0].GetTensorData<float>();
        const float* handednessScore = outputs[2].GetTensorData<float>();
        HandLandmarks hand;
        hand.presenceConfidence = presence;
        hand.detectionConfidence = palm.score;
        hand.handedness = handednessScore[0] >= 0.5F ? Handedness::Left : Handedness::Right;
        hand.frameSize = bgrImage.size();

        for (std::size_t point = 0; point < hand.points.size(); ++point)
        {
            const float x = screen[point * 3];
            const float y = screen[point * 3 + 1];
            const float z = screen[point * 3 + 2] * roiSide / LandmarkInputSize;
            hand.points[point][0] = inverse(0, 0) * x + inverse(0, 1) * y + inverse(0, 2);
            hand.points[point][1] = inverse(1, 0) * x + inverse(1, 1) * y + inverse(1, 2);
            hand.points[point][2] = z;
        }
        return hand;
    }

    std::optional<HandLandmarks> HandTracker::Infer(const cv::Mat& bgrImage, double& inferenceMs)
    {
        if (bgrImage.empty() || bgrImage.type() != CV_8UC3)
        {
            throw std::invalid_argument("HandTracker::Infer requires a non-empty BGR8 image.");
        }
        const auto startedAt = std::chrono::steady_clock::now();
        const auto palms = DetectPalms(bgrImage);
        std::optional<HandLandmarks> result;
        for (const auto& palm : palms)
        {
            result = DetectLandmarks(bgrImage, palm);
            if (result)
            {
                break;
            }
        }
        inferenceMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - startedAt).count();
        return result;
    }
}
