"""The reader of the NICT JLE corpus, on an interview written for this test."""
import pytest

from data_pipeline.nict_jle.load import Sentence, read_interview, read_turn

INTERVIEW = """<interview>
<head>
<SST_level>4</SST_level>
<SST_task2>garden</SST_task2>
<SST_task3>shopping_intermediate</SST_task3>
</head>
<body>
<stage1>
<A>Hello. How are you?</A>
<B>Fine, thank you.</B>
</stage1>
<stage2>
<task>
<A>Please describe the picture.</A>
<B><F>Er</F>. There is <R>a</R> a cat. It <v_agr odr="1" crr="sleeps">sleep</v_agr>.</B>
</task>
<followup>
<A><F>Mhm</F>. Do you have a garden, <H pn="B's name">XXX02</H>?</A>
<B>Yes. <.></.> I like <n_num odr="1" crr="flowers">flower</n_num>.</B>
</followup>
</stage2>
<stage3>
<task>
<B>How much is this?</B>
</task>
</stage3>
</body>
</interview>""".replace("\n", "\r\n")


def test_interview():
    interview = read_interview("file1", INTERVIEW)
    assert (interview.name, interview.level) == ("file1", 4)
    # The warm-up talk is left out
    assert [s.clean for s in interview.sentences] == [
        "There is a cat.", "It sleep.", "Yes.", "I like flower.", "How much is this?"]
    assert [s.corrected for s in interview.sentences][1:4] == [
        "It sleeps.", "Yes.", "I like flowers."]
    assert interview.sentences[0].spoken == "There is a a cat."
    (follow_up,) = interview.follow_ups
    assert follow_up.topic == "garden"
    assert follow_up.question == "Do you have a garden, Ken?"
    assert follow_up.answer == "Yes. I like flower."


def test_native_speakers_have_no_level():
    assert read_interview("n", "<body><stage2><B>Hi.</B></stage2></body>").level is None


@pytest.mark.parametrize("markup, spoken, clean, corrected", [
    # The outer correction already includes the inner one
    ('He <v_cmp odr="2" crr="wants to go"><v_agr odr="1" crr="wants">want</v_agr> go</v_cmp>.',
     "He want go.", "He want go.", "He wants to go."),
    # Marks that overlap
    ('I see <n_num crr="two dogs">two <OL>dog</n_num> there</OL>.',
     "I see two dog there.", "I see two dog there.", "I see two dogs there."),
    # Corrections inside abandoned speech do not count
    ('<SC>I <v_tns crr="went">go</v_tns></SC> we went.', "I go we went.", "We went.", "We went."),
    # Missing and unnecessary words, letters spelled one by one, Japanese words
    ('O K, I watch <at crr="the"></at> T V <prp_lxc2 crr="">to</prp_lxc2> <JP>ne</JP>.',
     "OK, I watch TV to ne.", "OK, I watch TV to ne.", "OK, I watch the TV ne."),
])
def test_marks(markup, spoken, clean, corrected):
    assert read_turn(markup) == [Sentence(spoken, clean, corrected)]
