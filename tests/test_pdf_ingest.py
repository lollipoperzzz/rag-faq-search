from app.pdf_ingest import slug_faq_id_from_filename


def test_slug_faq_id_from_filename():
    assert slug_faq_id_from_filename("My FAQ v2.pdf") == "pdf:My_FAQ_v2"
    assert slug_faq_id_from_filename(None).startswith("pdf:")
