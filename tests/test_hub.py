import pytest
from huggingface_hub import HfApi
from huggingface_hub.errors import OfflineModeIsEnabled

from tests.hub import FakeHub


def test_a_hub_call_the_fake_hub_does_not_replace_sends_no_request(hub: FakeHub) -> None:
    with pytest.raises(OfflineModeIsEnabled):
        HfApi().model_info('user/tiny')
