"""경험 저장 및 재사용 테스트 (SQLite)."""
from schemas import Experience, PostingInput, Profile, Skills
from storage import Storage


def test_experience_crud_and_persistence(tmp_path):
    db = tmp_path / "app.db"
    s = Storage(db)
    eid = s.add_experience(Experience(title="회로 설계 프로젝트", exp_type="프로젝트", description="OrCAD로 설계"))
    s.add_experience(Experience(title="마케팅 공모전", exp_type="공모전", description="SNS 캠페인 기획"))
    assert [e.title for e in s.list_experiences()] == ["회로 설계 프로젝트", "마케팅 공모전"]

    e = s.get_experience(eid)
    e.results = "시제품 완성"
    s.update_experience(e)
    assert s.get_experience(eid).results == "시제품 완성"

    s.delete_experience(eid)
    assert [e.title for e in s.list_experiences()] == ["마케팅 공모전"]

    # 프로그램을 다시 실행한 상황: 새 연결로 열어도 데이터가 남아 있어야 함
    s2 = Storage(db)
    assert [e.title for e in s2.list_experiences()] == ["마케팅 공모전"]


def test_profile_skills_posting_saved(tmp_path):
    s = Storage(tmp_path / "a.db")
    s.save_profile(Profile(desired_job="기계 설계", apply_type="인턴"))
    s.save_skills(Skills(certificates="일반기계기사"))
    s.save_current_posting(PostingInput(company="A사", body="공고"))
    s2 = Storage(tmp_path / "a.db")
    assert s2.load_profile().desired_job == "기계 설계"
    assert s2.load_skills().certificates == "일반기계기사"
    assert s2.load_current_posting().company == "A사"


def test_posting_history_no_duplicates(tmp_path):
    s = Storage(tmp_path / "a.db")
    p = PostingInput(company="A사", job_title="마케팅", body="본문")
    s.save_posting_history(p)
    s.save_posting_history(p)
    s.save_posting_history(PostingInput(company="B사", body="다른 본문"))
    hist = s.list_posting_history()
    assert len(hist) == 2 and hist[0][2].company == "B사"


def test_stage_cache(tmp_path):
    s = Storage(tmp_path / "a.db")
    assert s.cache_get("h1") is None
    s.cache_put("h1", "posting", {"company": "A"})
    assert s.cache_get("h1") == {"company": "A"}
    s.cache_clear()
    assert s.cache_get("h1") is None
