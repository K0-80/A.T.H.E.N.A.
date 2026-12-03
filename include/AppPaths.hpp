#pragma once

#include <filesystem>

namespace handmotioncap
{
    std::filesystem::path ExecutableDirectory();
    std::filesystem::path ModelDirectory();
    std::filesystem::path UserDataDirectory();
}
