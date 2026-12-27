import pathlib

import pytest

from job_agent.schemas import MasterProfile, TailoringPlan

PATH = pathlib.Path(__file__).parent.parent / "config" / "master_profile.yaml"


def test_master_profile_loads_and_guards_ids():
    profile = MasterProfile.load(str(PATH))
    TailoringPlan(project_ids=["proj_example_api"], bullet_ids=["proj_example_api_b1"]).validate_against(profile)
    with pytest.raises(ValueError):
        TailoringPlan(project_ids=["invented"]).validate_against(profile)
