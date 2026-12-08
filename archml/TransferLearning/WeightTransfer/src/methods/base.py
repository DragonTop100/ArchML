from typing import Protocol

from torch import nn


class TransferMethod[**Options, Result](Protocol):
    """Transfer into a Student in place using an existing Teacher.

    Implementations choose the required data, configuration and returned
    diagnostics. The modules can be full networks or the layers being transferred.
    """

    def __call__(self, teacher: nn.Module, student: nn.Module, /,
                 *args: Options.args, **kwargs: Options.kwargs) -> Result:
        ...
