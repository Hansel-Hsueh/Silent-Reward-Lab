"""Final display-only attack previews and opt-in native test fixtures."""
from pathlib import Path
import sys
def finish(root):
    p=Path(root)/'crates/sts-wasm/src/lib.rs';s=p.read_text(encoding='utf8');old='legal.iter().map(|a| json!({"action": a, "label": describe(&self.run, a)})).collect::<Vec<_>>()'
    new='''legal.iter().map(|a| { let mut entry=json!({"action":a,"label":describe(&self.run,a)});
                if let (Some(c),RunAction::Combat{action:PlayerAction::PlayCard{hand_index,target}})=(&self.run.combat,a) {
                    if let Some(card)=c.hand.get(*hand_index){let hits=c.card_hits(card,*target); if hits.count>0 {
                        entry["public_attack"]=json!({"hits":hits.count,"all":hits.all,"random_target":hits.random,
                            "display_damage":target.map(|t|c.card_damage_against(card,t))}); }} }
                entry }).collect::<Vec<_>>()'''
    if s.count(old)!=1:raise ValueError('unexpected view implementation')
    s=s.replace(old,new)+'\n'+(Path(__file__).with_name('fixture.rs')).read_text(encoding='utf8');p.write_text(s,encoding='utf8')
if __name__=='__main__':finish(sys.argv[1])
