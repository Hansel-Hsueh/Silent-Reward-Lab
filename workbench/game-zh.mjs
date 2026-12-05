// UI-only glossary. Unknown names/option text stay readable in their original form.
const key=s=>String(s??'').toLowerCase().replace(/[^a-z0-9]/g,'');
function glossary(entries){
  return new Map(entries.trim().split('\n').map(line=>{
    const [name,zh]=line.split('|');return [key(name),zh];
  }));
}

const names=glossary(`
Strike_G|打击
Defend_G|防御
Strike|打击
Defend|防御
Neutralize|中和
Survivor|生存者
Shiv|小刀
A Thousand Cuts|凌迟
Accuracy|精准
Acrobatics|杂技
Adrenaline|肾上腺素
After Image|余像
All Out Attack|全力攻击
Backflip|后空翻
Backstab|背刺
Bane|灾祸
Blade Dance|刀刃之舞
Blur|残影
Bouncing Flask|弹跳药瓶
Bullet Time|子弹时间
Burst|爆发
Calculated Gamble|计算下注
Caltrops|铁蒺藜
Catalyst|催化剂
Choke|勒脖
Cloak And Dagger|斗篷与匕首
Concentrate|全神贯注
Corpse Explosion|尸体爆炸
Crippling Poison|致残毒药
Dagger Spray|匕首雨
Dagger Throw|投掷匕首
Dash|冲刺
Deadly Poison|致命毒药
Deflect|偏折
Die Die Die|死吧死吧死吧
Distraction|声东击西
Dodge and Roll|闪躲翻滚
Doppelganger|分身
Endless Agony|无尽苦痛
Envenom|涂毒
Escape Plan|逃脱计划
Eviscerate|内脏切除
Expertise|独门技术
Finisher|终结技
Flechettes|飞镖
Flying Knee|飞膝
Footwork|凌波微步
Glass Knife|玻璃刀刃
Grand Finale|华丽收场
Heel Hook|足跟勾
Infinite Blades|无限刀刃
Leg Sweep|扫腿
Malaise|萎靡
Masterful Stab|精巧刺击
Night Terror|梦魇
Nightmare|梦魇
Noxious Fumes|毒雾
Outmaneuver|抢占先机
Phantasmal Killer|幻影杀手
Piercing Wail|尖啸
Poisoned Stab|带毒刺击
Predator|猎杀者
Prepared|早有准备
Quick Slash|快斩
Reflex|本能反应
Riddle With Holes|千穿百刺
Setup|预备
Skewer|串刺
Slice|切割
Sneaky Strike|隐秘打击
Underhanded Strike|隐秘打击
Storm of Steel|钢铁风暴
Sucker Punch|突然一拳
Tactician|战术大师
Terror|恐怖
Tools of the Trade|必备工具
Unload|倾泻
Venomology|炼制药水
Alchemize|炼制药水
Well Laid Plans|精心计划
Wraith Form|幽魂形态
Wraith Form v2|幽魂形态
Apotheosis|神化
Bandage Up|包扎
Dramatic Entrance|闪亮登场
Flash of Steel|钢铁之闪
Good Instincts|良好直觉
Panacea|灵丹妙药
Panache|华丽
Purity|净化
Sadistic Nature|残虐天性
Swift Strike|迅捷打击
Trip|绊倒
Wound|伤口
Dazed|晕眩
Slimed|黏液
Burn|灼伤
Void|虚空
Ascenders Bane|进阶之灾
Clumsy|笨拙
Decay|腐朽
Doubt|疑虑
Injury|受伤
Normality|凡庸
Pain|疼痛
Parasite|寄生
Regret|悔恨
Shame|羞耻
Cultist|邪教徒
Jaw Worm|颚虫
Fuzzy Louse Normal|红虱虫
Fuzzy Louse Defensive|绿虱虫
Red Louse|红虱虫
Green Louse|绿虱虫
Acid Slime S|小酸液史莱姆
Acid Slime M|中酸液史莱姆
Acid Slime L|大酸液史莱姆
Spike Slime S|小尖刺史莱姆
Spike Slime M|中尖刺史莱姆
Spike Slime L|大尖刺史莱姆
Blue Slaver|蓝衣奴隶贩子
Red Slaver|红衣奴隶贩子
Looters|小偷
Looter|小偷
Mugger|强盗
Fungi Beast|真菌兽
Gremlin Nob|地精大块头
Lagavulin|乐加维林
Sentry|哨卫
Slime Boss|史莱姆老大
The Guardian|守护者
Hexaghost|六火亡魂
Byrd|鸟居
Chosen|异教徒
Snake Plant|蛇花
Snecko|异蛇
Spheric Guardian|球形守护者
Centurion|百夫长
Mystic|神秘术士
Shelled Parasite|带壳寄生怪
Book of Stabbing|扎人的书
Gremlin Leader|地精首领
Taskmaster|监工
The Champ|勇士
Bronze Automaton|铜制机械人
Bronze Orb|铜球
The Collector|收藏家
Torch Head|火炬头
Darkling|黑暗之子
Orb Walker|球状行者
Giant Head|巨型头颅
Nemesis|天罚
Reptomancer|蛇女
Transient|瞬态怪
Time Eater|时间吞噬者
Awakened One|觉醒者
Donu|甜圈
Deca|八体
Spire Shield|高塔之盾
Spire Spear|高塔之矛
Corrupt Heart|腐化之心
Ring of the Snake|蛇之戒指
Ring of the Serpent|蛇之戒
Neows Lament|涅奥的悲恸
Frozen Eye|冰冻之眼
Winged Greaves|飞靴
Sacred Bark|神圣树皮
Singing Bowl|唱碗
Shovel|铲子
Girya|壶铃
Peace Pipe|和平烟斗
Snake Skull|蛇头骨
Snecko Skull|异蛇头骨
Vajra|金刚杵
Anchor|船锚
Bag of Preparation|准备背包
Bag of Marbles|弹珠袋
Kunai|苦无
Shuriken|手里剑
Ornamental Fan|折扇
Potion Belt|药水腰带
Smiling Mask|微笑面具
Sundial|日晷
Empty Cage|空鸟笼
Black Star|黑星
Sozu|添水
Coffee Dripper|咖啡滤杯
Cursed Key|诅咒钥匙
Runic Pyramid|符文金字塔
Velvet Choker|天鹅绒颈圈
Philosophers Stone|贤者之石
Snecko Eye|异蛇之眼
Ice Cream|冰淇淋
Meat on the Bone|带骨肉
Preserved Insect|保存好的昆虫
Fire Potion|火焰药水
Explosive Potion|爆炸药水
Block Potion|格挡药水
Poison Potion|毒药水
Weak Potion|虚弱药水
Fear Potion|恐惧药水
Dexterity Potion|敏捷药水
Strength Potion|力量药水
Energy Potion|能量药水
Swift Potion|迅捷药水
Skill Potion|技能药水
Attack Potion|攻击药水
Power Potion|能力药水
Flex Potion|类固醇药水
Fruit Juice|果汁
Fairy in a Bottle|瓶中精灵
Smoke Bomb|烟雾弹
Duplication Potion|复制药水
Ghost in a Jar|罐装幽灵
Liquid Bronze|铜液
Ancient Potion|远古药水
Artifact|人工制品
Strength|力量
Dexterity|敏捷
Vulnerable|易伤
Weak|虚弱
Frail|脆弱
Poison|中毒
Intangible|无实体
IntangiblePlayer|无实体
Ritual|仪式
Curl Up|蜷缩
Angry|愤怒
Thorns|荆棘
Metallicize|金属化
Plated Armor|多层护甲
Mode Shift|模式转换
Malleable|可塑性
Regeneration|再生
Rage|狂怒
Entangled|缠身
No Draw|无法抽牌
Match and Keep!|配对游戏
Living Wall|活墙
Golden Idol|金神像
Big Fish|大鱼
The Cleric|牧师
Golden Shrine|黄金神龛
Scrap Ooze|废品软泥
World of Goop|黏液世界
Dead Adventurer|死去的冒险者
Shining Light|闪耀之光
Wheel of Change|变化之轮
The Library|图书馆
The Nest|巢穴
Sssserpent|嘶嘶蛇
Mushrooms|蘑菇
Wing Statue|翼之雕像
Masked Bandits|蒙面强盗
The Joust|比武大会
Forgotten Altar|被遗忘的祭坛
Vampires|吸血鬼
We Meet Again|我们又见面了
Falling|坠落
Mind Bloom|心灵绽放
Sensory Stone|感知石
Moai Head|摩艾石像
The Lab|实验室
Lab|实验室
Purifier|净化神龛
Transmogrifier|转变神龛
Upgrade Shrine|升级神龛
`);

export function gameName(value){
  return names.get(key(value))??(value||'—');
}
export function cardName(card){
  if(!card)return '未知牌';
  const english=card.name??card.id,base=names.get(key(card.id))??names.get(key(english?.replace(/\+\d*$/, '')));
  return base?base+(english?.match(/\+\d*$/)?.[0]??(card.upgraded?'+':'')):(english??'未知牌');
}
const itemName=item=>item?names.get(key(item.id))??gameName(item.name??item.id):'空药水槽';
export const roomName=type=>({Monster:'普通战斗',Elite:'精英战斗',Event:'未知房间',Rest:'休息处',
  Shop:'商店',Treasure:'宝箱',Boss:'首领'}[type]??type);
export const sceneName=type=>({neow:'涅奥的祝福',map:'地图',combat:'战斗',rewards:'战利品',
  card_reward:'卡牌奖励',grid:'选择卡牌',rest:'休息处',boss_relic:'首领奖励',shop:'商店',event:'事件'}[type]??type);
export const cardType=type=>({Attack:'攻击',Skill:'技能',Power:'能力',Status:'状态',Curse:'诅咒'}[type]);
export const endingName=stop=>({Won:'胜利',Lost:'战败',Abandoned:'放弃'}[stop]??stop);
export const intentName=intent=>({Unknown:'意图未知',Attack:'攻击',AttackBuff:'攻击 · 强化',
  AttackDebuff:'攻击 · 弱化',AttackDefend:'攻击 · 格挡',Buff:'强化',Debuff:'弱化',
  StrongDebuff:'强力弱化',Defend:'格挡',DefendDebuff:'格挡 · 弱化',DefendBuff:'格挡 · 强化',
  Escape:'逃跑',Magic:'特殊行动',Sleep:'沉睡',Stun:'眩晕',None:'无意图'}[intent]??intent);
export const potionName=itemName;
export const displayCost=cost=>cost===-1?'X':cost>=0?String(cost):null;

const purposes={Upgrade:'升级',Smith:'升级',Remove:'移除',ShopPurge:'移除',Toke:'移除',Transform:'变化',
  EventTransform:'变化',Astrolabe:'变化并升级',Bonfire:'献祭',Duplicate:'复制',Discard:'弃置',
  Exhaust:'消耗',Retain:'保留',PutOnDeck:'放到抽牌堆顶',DiscardToTopOfDeck:'放到抽牌堆顶'};
const simple=new Map(Object.entries({end_turn:'结束回合',proceed:'继续',rest:'休息',smith:'锻造（升级一张牌）',
  lift:'举重（壶铃）',toke:'抽烟（和平烟斗）',dig:'挖掘（铲子）',recall:'回忆（取得红宝石钥匙）',
  skip_cards:'跳过卡牌奖励',singing_bowl:'唱碗：最大生命值 +2'}));
const eventButtons=new Map(Object.entries({leave:'离开',proceed:'继续',continue:'继续',open:'打开',pray:'祈祷',
  heal:'治疗',remove:'移除卡牌',transform:'变化卡牌',upgrade:'升级卡牌',fight:'战斗',flee:'逃离',
  ignore:'无视',accept:'接受',refuse:'拒绝',take:'拿取',read:'阅读',drink:'喝下',sleep:'睡觉',
  smash:'砸开',take_gold:'拿取金币'}));
const blessings=new Map(Object.entries({
  'choose a rare colourless card':'选择一张稀有无色牌','choose a card for your deck':'选择一张牌加入牌组',
  'get a random rare card':'获得一张随机稀有牌','remove a card':'移除一张牌','upgrade a card':'升级一张牌',
  'choose a colourless card':'选择一张无色牌','transform a card':'变化一张牌',
  'get 3 random potions':'获得 3 瓶随机药水','get a random common relic':'获得一件随机普通遗物',
  'gain 10% max hp':'最大生命值 +10%','gain 100 gold':'获得 100 金币',
  'the enemies of your next 3 fights start at 1 hp':'接下来 3 场战斗的敌人以 1 点生命值开场',
  'remove 2 cards':'移除两张牌','transform 2 cards':'变化两张牌','get a random rare relic':'获得一件随机稀有遗物',
  'choose a rare card':'选择一张稀有牌','gain 250 gold':'获得 250 金币','gain 20% max hp':'最大生命值 +20%',
  'swap your starting relic for a random boss relic':'用初始遗物交换一件随机首领遗物',
  'lose 10% max hp':'最大生命值 −10%','lose all your gold':'失去全部金币',
  'gain a curse':'获得一张诅咒','lose 30% of your hp':'失去 30% 的生命值'
}));

export function actionText(a){
  if(simple.has(a.type))return simple.get(a.type);
  const target=a.target?' → '+gameName(a.target.name):'';
  switch(a.type){
    case 'play_card':return a.card?'打出「'+cardName(a.card)+'」'+target:a.label;
    case 'use_potion':return '使用「'+itemName(a.item)+'」'+target;
    case 'discard_potion':return '丢弃「'+itemName(a.item)+'」';
    case 'pick_card':return '拿取「'+cardName(a.card)+'」';
    case 'choose':case 'select':{
      const purpose=Object.hasOwn(purposes,a.purpose)?purposes[a.purpose]:'选择';
      if(a.n&&a.cards.length!==a.n)return a.label;
      return purpose+'：'+(a.cards.map(cardName).join('、')||'不选');
    }
    case 'path':return '前往'+roomName(a.room??'Boss')+' · 第 '+a.column+' 列';
    case 'buy_card':case 'buy_relic':case 'buy_potion':
      return a.item?'购买「'+(a.card?cardName(a.card):itemName(a.item))+'」 · '+a.price+' 金币':a.label;
    case 'purge':return a.price==null?'移除一张牌':'支付 '+a.price+' 金币移除一张牌';
    case 'boss_relic':return '选择遗物「'+itemName(a.item)+'」';
    case 'take_reward':{
      const item=a.item;
      switch(item?.type){
        case 'gold':case 'stolen_gold':return '拾取 '+item.amount+' 金币';
        case 'relic':case 'potion':return '拾取「'+itemName(item)+'」';
        case 'cards':return '查看卡牌奖励';
        case 'emerald_key':return '拾取绿宝石钥匙';
        case 'sapphire_key':return '拾取蓝宝石钥匙';
        default:return a.label;
      }
    }
    case 'neow':
      return a.option?.split(/, but /i).map(text=>blessings.get(text.toLowerCase())??text).join('；代价：')??a.label;
    case 'event_choice':{
      if(!a.option)return a.label;
      const flip=a.option.match(/^flip (?:card )?(\d+)$/i);
      return flip?'翻开第 '+flip[1]+' 张牌':eventButtons.get(a.option.toLowerCase())??a.option;
    }
    default:return a.label;
  }
}
