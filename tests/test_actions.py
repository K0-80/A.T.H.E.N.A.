import subprocess
import unittest
from unittest.mock import Mock

from friday_gestures.actions import launch_powershell, powershell_arguments


class PowerShellActionTests(unittest.TestCase):
    def test_builds_powershell_arguments_without_shell_interpolation(self) -> None:
        script = "Write-Output 'gesture action'"
        self.assertEqual(
            [
                "powershell.exe",
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                script,
            ],
            powershell_arguments(script),
        )

    def test_rejects_empty_command_text(self) -> None:
        with self.assertRaises(ValueError):
            powershell_arguments("  ")

    def test_disarmed_action_never_starts_a_process(self) -> None:
        popen = Mock()
        self.assertIsNone(
            launch_powershell(
                "Remove-Item important.txt",
                armed=False,
                popen=popen,
            )
        )
        popen.assert_not_called()

    def test_armed_action_uses_the_injected_process_factory(self) -> None:
        process = Mock()
        popen = Mock(return_value=process)
        result = launch_powershell(
            "Write-Output 'test'",
            armed=True,
            popen=popen,
        )
        self.assertIs(process, result)
        self.assertEqual(
            powershell_arguments("Write-Output 'test'"),
            popen.call_args.args[0],
        )
        self.assertEqual(subprocess.PIPE, popen.call_args.kwargs["stdout"])
        self.assertEqual(subprocess.STDOUT, popen.call_args.kwargs["stderr"])


if __name__ == "__main__":
    unittest.main()
