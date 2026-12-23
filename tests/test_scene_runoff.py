"""Offline equal-vote regression, without platform setup, media or historical responses."""
import io
import json
from types import SimpleNamespace as NS
import unittest

from highlight_agent.advanced import scene_anchor as Anchor, scene_backend as Backend, scene_highlight as H


def fail(*args, **kwargs):
    raise AssertionError('unexpected call')


class SceneRunoffTest(unittest.TestCase):
    def test_pair_callback_and_replay(self):
        if not __debug__:
            self.fail('assertions required')
        def trial(n,answers,text='A'):
            seq=iter(answers);log=io.StringIO()
            def pair(png,prompt):
                if '二选一' not in prompt:return 0.0
                m=next(seq)
                if isinstance(m,Exception):raise m
                return m
            cb=Backend._PairCallback(NS(compare_pair=pair,last_stats={'mode':'image_pair','grid':[[1,34,42]]}),NS(ranges=range(1,n+1),check=lambda:None,render=lambda ids:(b'fixture',[])),log)
            ids=list(range(1,n+1))
            session=H._Session(lambda *a,**kw:text,None,None)
            anchors,_=Anchor.compare_groups(session,cb,[(1,ids)],fail,2,targets={1:'QA'},facts={i:'QA' for i in ids})
            row=anchors[0];Anchor.validate_ranking(row)
            assert [json.loads(x)['phase'] for x in log.getvalue().splitlines()].count('tiebreak')==n-1
            return row
        assert trial(2,[1.0])['main']==1 and trial(2,[-1.0])['main']==2
        assert trial(2,[0.0],'B')['main']==2
        row=trial(3,[-1.0,1.0]);assert row['main']==2 and [x['ids'] for x in row['runoff']]==[[1,2],[2,3]]
        for args,exc in [((2,[0.0],'X'),H.SceneResponseError),((2,[TimeoutError()]),TimeoutError),((2,[float('nan')]),ValueError)]:
            try:trial(*args)
            except exc:continue
            raise AssertionError(args)
        for bad in [dict(row,main=3),dict(row,runoff=[]),{k:v for k,v in row.items() if k!='runoff'}]:
            try:Anchor.validate_ranking(bad)
            except ValueError:continue
            raise AssertionError('tamper')
