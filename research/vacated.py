"""Role-change adjustment: when recent regulars are out, their target/carry/attempt shares go to teammates who play.
For each team-game: candidates = players who appeared for this team in any of its last 3 games.
Absent = candidates not playing this game (in the app: ESPN/nflverse injury report status Out/Doubtful, or inactive).
Present players' shares are scaled up so the team's total share is preserved:
  share_i' = share_i * (sum present + sum absent) / sum present, capped at x3, separately for targets, carries, pass attempts.
QB attempts: if the absent player had the team's biggest attempt share, the present QB with the biggest share inherits it."""
import numpy as np, pandas as pd


def rates_after(df, P, pr):
    """Each player's shrunk share rates INCLUDING the game in this row (used for absent players' last known role)."""
    a = P['a']; TPA, TCA = 34.0, 26.0; m = P['m_share']
    pos = df.position.replace({'FB': 'RB'})
    g = lambda k: pos.map(lambda p: pr[p][k]).values
    St = a * df.S_targets + df.targets; Sp = a * df.S_team_pass_att + df.team_pass_att
    Sc = a * df.S_carries + df.carries; Sr = a * df.S_team_carries + df.team_carries
    Sa = a * df.S_attempts + df.attempts
    return pd.DataFrame(dict(tgt=(St + m * g('tgt') * TPA) / (Sp + m * TPA), car=(Sc + m * g('car') * TCA) / (Sr + m * TCA),
                             att=(Sa + m * g('att') * TPA) / (Sp + m * TPA)), index=df.index)


def shares_now(df, P, pr):
    TPA, TCA = 34.0, 26.0; m = P['m_share']
    pos = df.position.replace({'FB': 'RB'})
    g = lambda k: pos.map(lambda p: pr[p][k]).values
    return pd.DataFrame(dict(tgt=(df.S_targets + m * g('tgt') * TPA) / (df.S_team_pass_att + m * TPA),
                             car=(df.S_carries + m * g('car') * TCA) / (df.S_team_carries + m * TCA),
                             att=(df.S_attempts + m * g('att') * TPA) / (df.S_team_pass_att + m * TPA)), index=df.index)


REG_MIN = dict(tgt=0.10, car=0.25, att=0.60)  # raw recent share needed to count as a regular


def raw_after(df, P):
    """Raw (unshrunk) decayed shares including this row's game."""
    a = P['a']
    St = a * df.S_targets + df.targets; Sp = a * df.S_team_pass_att + df.team_pass_att
    Sc = a * df.S_carries + df.carries; Sr = a * df.S_team_carries + df.team_carries
    Sa = a * df.S_attempts + df.attempts
    return pd.DataFrame(dict(tgt=St / Sp.clip(lower=1), car=Sc / Sr.clip(lower=1), att=Sa / Sp.clip(lower=1)), index=df.index)


def vacated_multipliers(df, P, pr, window=3, cap=2.0):
    df = df.copy()
    tg = df.drop_duplicates(['game_id', 'team'])[['game_id', 'team', 'gameday', 'gametime']].sort_values(['gameday', 'gametime', 'game_id'])
    tg['tidx'] = tg.groupby('team').cumcount()
    df = df.merge(tg[['game_id', 'team', 'tidx']], on=['game_id', 'team'], how='left')
    raw = raw_after(df, P); now = shares_now(df, P, pr)
    df['pos2'] = df.position.replace({'FB': 'RB'})
    last = pd.concat([df[['player_id', 'team', 'tidx', 'pos2']], raw], axis=1)
    out = np.ones((len(df), 3)); info = np.zeros((len(df), 3))
    by_team = {t: q for t, q in last.groupby('team')}
    for (gid, team), idx in df.groupby(['game_id', 'team']).indices.items():
        t = df.tidx.iloc[idx[0]]
        hist = by_team[team]; h = hist[(hist.tidx < t) & (hist.tidx >= t - window)]
        if h.empty: continue
        apps = h.groupby('player_id').size()
        lastrole = h.sort_values('tidx').groupby('player_id').tail(1).set_index('player_id')
        lastrole = lastrole[apps.reindex(lastrole.index) >= min(2, h.tidx.nunique())]
        present = set(df.player_id.iloc[idx])
        absent = lastrole[~lastrole.index.isin(present)]
        if absent.empty: continue
        pres = now.iloc[idx]
        for j, k in enumerate(['tgt', 'car', 'att']):
            reg = absent[absent[k] >= REG_MIN[k]]
            if reg.empty: continue
            A = reg[k].sum()
            if k == 'att':
                qb_i = pres[k].values.argmax()
                mult = np.ones(len(idx)); mult[qb_i] = min(cap * 3, max(1.0, (A) / max(pres[k].values[qb_i], 1e-6)))
                out[idx, j] = mult; info[idx, j] = A
            else:
                ppos = df.pos2.iloc[idx].values
                for pos_, A_pos in reg.groupby('pos2')[k].sum().items():
                    sel = ppos == pos_
                    S = pres[k].values[sel].sum()
                    if S <= 0: continue
                    m_ = min(cap, (S + A_pos) / S)
                    out[np.asarray(idx)[sel], j] = np.maximum(out[np.asarray(idx)[sel], j], m_)
                    info[np.asarray(idx)[sel], j] += A_pos
    df[['m_tgt', 'm_car', 'm_att']] = out; df[['vac_tgt', 'vac_car', 'vac_att']] = info
    return df
