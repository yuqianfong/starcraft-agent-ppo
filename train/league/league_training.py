import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass
import nashpy as nash


@dataclass
class LeagueConfig:
    """League 配置"""
    num_main_agents: int = 1
    num_exploiters: int = 2
    num_league_exploiters: int = 2
    initial_rating: float = 1500.0
    k_factor: float = 32.0
    match_making_delay: int = 10
    min_valid_matches: int = 5


class LeagueManager:
    """管理 League 中的所有代理"""

    def __init__(self, config: LeagueConfig):
        self.config = config
        self.main_agents = []
        self.exploiters = []
        self.league_exploiters = []
        self.payoff_matrix = PayoffMatrix()
        self.match_maker = MatchMaker(config)
        self.historical_matches = []

    async def add_agent(self, agent, agent_type: str) -> None:
        """添加新代理到聯盟"""
        agent.rating = self.config.initial_rating
        if agent_type == "main":
            self.main_agents.append(agent)
        elif agent_type == "exploiter":
            self.exploiters.append(agent)
        elif agent_type == "league":
            self.league_exploiters.append(agent)

    async def update_payoff(self, agent1, agent2, result: float) -> None:
        """更新支付矩陣"""
        self.payoff_matrix.update(agent1, agent2, result)
        self._update_ratings(agent1, agent2, result)

    def _update_ratings(self, agent1, agent2, result: float) -> None:
        """更新ELO評分"""
        expected1 = 1 / (1 + 10 ** ((agent2.rating - agent1.rating) / 400))
        expected2 = 1 - expected1

        agent1.rating += self.config.k_factor * (result - expected1)
        agent2.rating += self.config.k_factor * ((1 - result) - expected2)

    async def get_training_matches(self) -> List[Tuple]:
        """獲取訓練配對"""
        return await self.match_maker.make_matches(
            self.main_agents,
            self.exploiters,
            self.league_exploiters,
            self.historical_matches
        )


class MatchMaker:
    """配對系統"""

    def __init__(self, config: LeagueConfig):
        self.config = config
        self.last_matches = {}

    async def make_matches(self, main_agents, exploiters, league_exploiters, historical_matches) -> List[Tuple]:
        """創建配對"""
        matches = []
        available_agents = main_agents + exploiters + league_exploiters

        for agent in available_agents:
            if self._can_make_match(agent):
                opponent = self._select_opponent(
                    agent,
                    available_agents,
                    historical_matches
                )
                if opponent:
                    matches.append((agent, opponent))
                    self.last_matches[agent] = self.config.match_making_delay

        return matches

    def _can_make_match(self, agent) -> bool:
        """檢查是否可以配對"""
        return self.last_matches.get(agent, 0) <= 0

    def _select_opponent(self, agent, available_agents, historical_matches) -> Optional:
        """選擇對手"""
        valid_opponents = [
            a for a in available_agents
            if a != agent and self._can_make_match(a)
        ]

        if not valid_opponents:
            return None

        # 基於歷史記錄和評分選擇對手
        opponent_scores = []
        for opponent in valid_opponents:
            score = self._calculate_match_score(agent, opponent, historical_matches)
            opponent_scores.append((opponent, score))

        opponent_scores.sort(key=lambda x: x[1], reverse=True)
        return opponent_scores[0][0]

    def _calculate_match_score(self, agent1, agent2, historical_matches) -> float:
        """計算配對分數"""
        historical_score = self._get_historical_score(agent1, agent2, historical_matches)
        rating_diff = abs(agent1.rating - agent2.rating)

        return historical_score - rating_diff / 400.0


class PayoffMatrix:
    """支付矩陣處理"""

    def __init__(self):
        self.matrix = {}
        self.nash_distribution = None

    def update(self, agent1, agent2, result: float) -> None:
        """更新支付矩陣"""
        if agent1 not in self.matrix:
            self.matrix[agent1] = {}
        if agent2 not in self.matrix:
            self.matrix[agent2] = {}

        self.matrix[agent1][agent2] = result
        self.matrix[agent2][agent1] = 1 - result

        self._update_nash_distribution()

    def _update_nash_distribution(self) -> None:
        """計算Nash分布"""
        try:
            agents = list(self.matrix.keys())
            n = len(agents)
            if n < 2:
                return

            # 構建支付矩陣
            payoff_matrix = np.zeros((n, n))
            for i, agent1 in enumerate(agents):
                for j, agent2 in enumerate(agents):
                    payoff_matrix[i, j] = self.matrix[agent1].get(agent2, 0.5)

            # 使用nashpy計算Nash均衡
            game = nash.Game(payoff_matrix, payoff_matrix.T)
            equilibria = list(game.support_enumeration())

            if equilibria:
                self.nash_distribution = {
                    agent: prob
                    for agent, prob in zip(agents, equilibria[0])
                }

        except Exception as e:
            logging.error(f"計算Nash分布時發生錯誤: {str(e)}")
            self.nash_distribution = None

    def get_nash_distribution(self) -> Optional[Dict]:
        """獲取Nash分布"""
        return self.nash_distribution
