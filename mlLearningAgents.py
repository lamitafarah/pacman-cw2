# mlLearningAgents.py
# parsons/27-mar-2017
#
# A stub for a reinforcement learning agent to work with the Pacman
# piece of the Berkeley AI project:
#
# http://ai.berkeley.edu/reinforcement.html
#
# As required by the licensing agreement for the PacMan AI we have:
#
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).

# This template was originally adapted to KCL by Simon Parsons, but then
# revised and updated to Py3 for the 2022 course by Dylan Cope and Lin Li

from __future__ import absolute_import
from __future__ import print_function

import random

from pacman import Directions, GameState
from pacman_utils.game import Agent
from pacman_utils import util


class GameStateFeatures:
    """
    Wrapper class around a game state where you can extract
    useful information for your Q-learning algorithm

    WARNING: We will use this class to test your code, but the functionality
    of this class will not be tested itself
    """

    def __init__(self, state: GameState):
        """
        Args:
            state: A given game state object
        """

        "*** YOUR CODE HERE ***"
        # store the data we need from the state, so that we can use it in our Q-learning algorithm
        self.ghostPos = tuple(state.getGhostPositions())
        self.pacmanPos = state.getPacmanPosition()
        self.food = tuple(tuple(row) for row in state.getFood().data) # store the food data as a tuple of tuples, so that it is hashable and can be used as a key in a dictionary

        # store legal actions for the state, so that we can use it in our Q-learning algorithm
        self.legalActions = state.getLegalPacmanActions()
        # remove the STOP action from legal actions, since we don't want to consider it in our Q-learning algorithm
        if Directions.STOP in self.legalActions:
            self.legalActions.remove(Directions.STOP)


    def __hash__(self):
        """
        Allows the state to be used as a key in a dictionary (the Q-table).
        """
        # We hash a tuple containing all the features that define this state
        return hash((self.pacmanPos, self.ghostPos, self.food))

    def __eq__(self, other):
        # Determines if two state objects represent the same game situation. If yes, return them as the same key.
        # This allows the Q-table to recognize when Pacman has returned 
        # to a previously visited state.

        # check if 'other' object is a GameStateFeatures object
        if not isinstance(other, GameStateFeatures):
            return False
        return (self.pacmanPos == other.pacmanPos and 
                self.ghostPos == other.ghostPos and 
                self.food == other.food)



class QLearnAgent(Agent):

    def __init__(self,
                 alpha: float = 0.2,
                 epsilon: float = 0.05,
                 gamma: float = 0.8,
                 maxAttempts: int = 30,
                 numTraining: int = 10):
        """
        These values are either passed from the command line (using -a alpha=0.5,...)
        or are set to the default values above.

        The given hyperparameters are suggestions and are not necessarily optimal
        so feel free to experiment with them.

        Args:
            alpha: learning rate
            epsilon: exploration rate
            gamma: discount factor
            maxAttempts: How many times to try each action in each state
            numTraining: number of training episodes
        """
        super().__init__()
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.gamma = float(gamma)
        self.maxAttempts = int(maxAttempts)
        self.numTraining = int(numTraining)
        # Count the number of games we have played
        self.episodesSoFar = 0


        # dictionary to store Q(s, a) values, where the keys are (state, action) pairs and the values are the corresponding Q-values
        self.qValues = {} 
        # dictionary to store (state, action) counts
        self.counts = {} 
        # max attempts
        self.maxAttempts = 20

        # tracking variables (used in getAction and final)
        self.lastState = None
        self.lastAction = None
        self.lastStateFeatures = None


    # Accessor functions for the variable episodesSoFar controlling learning
    def incrementEpisodesSoFar(self):
        self.episodesSoFar += 1

    def getEpisodesSoFar(self):
        return self.episodesSoFar

    def getNumTraining(self):
        return self.numTraining

    # Accessor functions for parameters
    def setEpsilon(self, value: float):
        self.epsilon = value

    def getAlpha(self) -> float:
        return self.alpha

    def setAlpha(self, value: float):
        self.alpha = value

    def getGamma(self) -> float:
        return self.gamma

    def getMaxAttempts(self) -> int:
        return self.maxAttempts

    # WARNING: You will be tested on the functionality of this method
    # DO NOT change the function signature
    @staticmethod
    def computeReward(startState: GameState,
                      endState: GameState) -> float:
        """
        Args:
            startState: A starting state
            endState: A resulting state

        Returns:
            The reward assigned for the given trajectory
        """
        "*** YOUR CODE HERE ***"

        # reward is the change in score between the two states = score(endState) - score(startState)
        return endState.getScore() - startState.getScore()

    # WARNING: You will be tested on the functionality of this method
    # DO NOT change the function signature
    def getQValue(self,
                  state: GameStateFeatures,
                  action: Directions) -> float:
        """
        Args:
            state: A given state
            action: Proposed action to take

        Returns:
            Q(state, action)
        """
        "*** YOUR CODE HERE ***"
        
        # return the estimated Q-value of taking the given action in the given state
        # if we have never taken this action in this state before, return 0
        return self.qValues.get((state, action), 0.0)


    # WARNING: You will be tested on the functionality of this method
    # DO NOT change the function signature
    def maxQValue(self, state: GameStateFeatures) -> float:
        """
        Args:
            state: The given state

        Returns:
            q_value: the maximum estimated Q-value attainable from the state
        """
        "*** YOUR CODE HERE ***"
        # get the legal actions for the given state
        actions = state.legalActions

        # if there are no legal actions, return 0 (since we can't take any action from this state)
        if not actions:
            return 0.0
        
        # choose which action taken from this state has the highest Q-value
        q_value = max([self.getQValue(state, a) for a in actions])

        return q_value

    # WARNING: You will be tested on the functionality of this method
    # DO NOT change the function signature
    def learn(self,
              state: GameStateFeatures,
              action: Directions,
              reward: float,
              nextState: GameStateFeatures):
        """
        Performs a Q-learning update

        Args:
            state: the initial state
            action: the action that was took
            nextState: the resulting state 
            reward: the reward received on this trajectory
        """
        "*** YOUR CODE HERE ***"
        # get the q value of the current state
        q_value = self.getQValue(state, action)
        # get the max q value attainable from the current state
        max_q_value_next_state = self.maxQValue(nextState)

        # Q-learning update rule:
        # Q(state, action)<-- Q(state, action) + alpha * (reward + gamma * maxQValue(nextState) - Q(state, action))
        new_q_value = q_value + self.getAlpha() * (reward + self.getGamma() * max_q_value_next_state - q_value)
        # update the stored Q-value for the state and action with the new Q-value   
        self.qValues[(state, action)] = new_q_value

    # WARNING: You will be tested on the functionality of this method
    # DO NOT change the function signature
    def updateCount(self,
                    state: GameStateFeatures,
                    action: Directions):
        """
        Updates the stored visitation counts.

        Args:
            state: Starting state
            action: Action taken
        """
        "*** YOUR CODE HERE ***"

        # increment the count every time a specific state-action pair is visited
        current_count = self.counts.get((state, action), 0) #initially counts are 0
        self.counts[(state, action)] = current_count + 1

    # WARNING: You will be tested on the functionality of this method
    # DO NOT change the function signature
    def getCount(self,
                 state: GameStateFeatures,
                 action: Directions) -> int:
        """
        Args:
            state: Starting state
            action: Action taken

        Returns:
            Number of times that the action has been taken in a given state
        """
        "*** YOUR CODE HERE ***"
        # Return the count from our dictionary, defaulting to 0
        return self.counts.get((state, action), 0)

    # WARNING: You will be tested on the functionality of this method
    # DO NOT change the function signature
    def explorationFn(self,
                      utility: float,
                      counts: int) -> float:
        """
        Computes exploration function.
        Return a value based on the counts

        HINT: Do a greed-pick or a least-pick

        Args:
            utility: expected utility for taking some action a in some given state s
            counts: counts for having taken visited

        Returns:
            The exploration value
        """
        "*** YOUR CODE HERE ***"

        # utility: The current learned Q-value for a specific state-action pair.
        # counts: How many times Pacman has actually taken that action in that state.

        # The goal is to return a value that is very high if the counts are low, to encourage pacman to visit these states
        # and returns the actual utility once the counts are high enough
        # check FAQ 2.11

        if counts < self.maxAttempts:
            return 99999.0  
        else:
            return utility

    # helper function
    def computeActionFromQValues(self, state: GameStateFeatures) -> Directions:
            """
            Returns the best action to take in a state based on the 
            exploration function.
            """
            legalActions = state.legalActions
            if not legalActions:
                return None

            # calculate exploration values for all legal actions
            exploration_values = []
            # for every legal action, get its q_value and how many times it is visited 
            for action in legalActions: 
                q_val = self.getQValue(state, action)
                count = self.getCount(state, action)
                # combine q-value and visit count into one score
                res = self.explorationFn(q_val, count)
                exploration_values.append((res, action))

            # find the maximum exploration value in the list we just built
            max_val = max(exploration_values, key=lambda x: x[0])[0]
            
          
            # pair[0] = exploration value ,pair[1] = action 
            best_actions = [pair[1] for pair in exploration_values if pair[0] == max_val]

            # handle ties randomly for better exploration
            return random.choice(best_actions)



    # WARNING: You will be tested on the functionality of this method
    # DO NOT change the function signature
    def getAction(self, state: GameState) -> Directions:
        """
        Choose an action to take to maximise reward while
        balancing gathering data for learning

        If you wish to use epsilon-greedy exploration, implement it in this method.
        HINT: look at pacman_utils.util.flipCoin

        Args:
            state: the current state

        Returns:
            The action to take
        """
        # The data we have about the state of the game
        legal = state.getLegalPacmanActions()
        if Directions.STOP in legal:
            legal.remove(Directions.STOP)

        # logging to help you understand the inputs, feel free to remove
        # print("Legal moves: ", legal)
        # print("Pacman position: ", state.getPacmanPosition())
        # print("Ghost positions:", state.getGhostPositions())
        # print("Food locations: ")
        # print(state.getFood())
        # print("Score: ", state.getScore())

        stateFeatures = GameStateFeatures(state)

        # learning phase:
        # check if we have a previous state/action to learn from
        if self.lastState is not None:
            # Calculate reward gained from the transition lastState -> current state
            reward = self.computeReward(self.lastState, state)
            # Perform the Q-learning update
            # stateFeatures  (where Pacman is now) becomes the nextState variable inside the learn function
            # pacman learns the previous state value after moving to the next state
            self.learn(self.lastStateFeatures, self.lastAction, reward, stateFeatures)

        # decision phase: (Epsilon-Greedy)
        action = None
        # decide between exploration and exploitation
        if util.flipCoin(self.epsilon):
            # Explore: pick a random legal action
            action = random.choice(legal)
        else:
            # Exploit: pick the best action based on Q-values
            action = self.computeActionFromQValues(stateFeatures)

        # update
        # record that we took this action in this state
        self.updateCount(stateFeatures, action)

        # store these variables so we can use them for learning in the NEXT step
        self.lastState = state
        self.lastStateFeatures = stateFeatures
        self.lastAction = action

        return action

    def final(self, state: GameState):
        """
        Handle the end of episodes.
        This is called by the game after a win or a loss.

        Args:
            state: the final game state
        """
        # getAction only runs when Pacman is making a move, it will never learn from the very last move of the game (the move where he wins or dies)
        # we have to learn from the final move that led to the terminal state by repeating the logic here:
        if self.lastState is not None:
            reward = self.computeReward(self.lastState, state)
            stateFeatures = GameStateFeatures(state)
            # update Q values for the final action taken
            self.learn(self.lastStateFeatures, self.lastAction, reward, stateFeatures)
        
        # reset tracking variables for the start of the next game
        self.lastState = None
        self.lastAction = None
        self.lastStateFeatures = None

        print(f"Game {self.getEpisodesSoFar()} just ended!")

        
        # Keep track of the number of games played, and set learning
        # parameters to zero when we are done with the pre-set number
        # of training episodes
        self.incrementEpisodesSoFar()
        if self.getEpisodesSoFar() == self.getNumTraining():
            msg = 'Training Done (turning off epsilon and alpha)'
            print('%s\n%s' % (msg, '-' * len(msg)))
            self.setAlpha(0)
            self.setEpsilon(0)
