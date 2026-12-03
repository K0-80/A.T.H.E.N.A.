#include "AppPaths.hpp"

#include <Windows.h>
#include <ShlObj.h>

#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace handmotioncap
{
    std::filesystem::path ExecutableDirectory()
    {
        std::vector<wchar_t> buffer(512);
        for (;;)
        {
            const DWORD length = GetModuleFileNameW(nullptr, buffer.data(),
                static_cast<DWORD>(buffer.size()));
            if (length == 0)
            {
                throw std::system_error(static_cast<int>(GetLastError()),
                    std::system_category(), "GetModuleFileNameW failed");
            }
            if (length < buffer.size() - 1)
            {
                return std::filesystem::path(std::wstring(buffer.data(), length)).parent_path();
            }
            if (buffer.size() >= 32768)
            {
                throw std::runtime_error("Executable path exceeds the supported Windows path length.");
            }
            buffer.resize(buffer.size() * 2);
        }
    }

    std::filesystem::path ModelDirectory()
    {
        return ExecutableDirectory() / L"assets" / L"models";
    }

    std::filesystem::path UserDataDirectory()
    {
        PWSTR appDataPath = nullptr;
        const HRESULT result = SHGetKnownFolderPath(FOLDERID_RoamingAppData, 0, nullptr, &appDataPath);
        if (FAILED(result))
        {
            throw std::system_error(static_cast<int>(result), std::system_category(),
                "SHGetKnownFolderPath(FOLDERID_RoamingAppData) failed");
        }

        const std::filesystem::path path = std::filesystem::path(appDataPath) / L"HandMotionCap";
        CoTaskMemFree(appDataPath);
        return path;
    }
}
