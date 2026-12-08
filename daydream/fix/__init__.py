"""The fix loop: confined fix rounds, verification, test-and-heal, commit/push and remote CI.

``loop.run_fix_loop`` is the entry point; ``deep`` hands it a ``loop.FixRun`` and this
package never imports ``deep``.
"""
