"""Connect 4 rules, with no user interface (see play.py for the pygame window)."""

from enum import Enum

import numpy as np

ROWS = 6
COLUMNS = 7
CONNECT = 4

EMPTY = 0
PLAYER1 = 1
PLAYER2 = 2

# Each player's chips are also kept as the bits of one integer ("bitboard"), which
# makes checking for four in a row a handful of bit operations. Bit
# column * _COLUMN_BITS + height is the cell `height` chips up from the bottom of
# `column`. Each column has one spare bit on top, so lines can't wrap into the next column.
_COLUMN_BITS = ROWS + 1
# Bit distance between neighbouring cells: up a column, along a row, and both diagonals.
_SHIFTS = (1, _COLUMN_BITS, _COLUMN_BITS - 1, _COLUMN_BITS + 1)
_BOTTOM_ROW = sum(1 << column * _COLUMN_BITS for column in range(COLUMNS))
_ALL_CELLS = _BOTTOM_ROW * ((1 << ROWS) - 1)  # every cell of the board, no spare bits
# Bit steps for the directions _winning_line follows, in the order it tries them:
# along a row, down a column, and the two diagonals going down.
_LINE_STEPS = (_COLUMN_BITS, -1, _COLUMN_BITS - 1, -_COLUMN_BITS - 1)


def _has_four(bits: int) -> bool:
    """Whether a bitboard contains four in a row in any direction."""
    for shift in _SHIFTS:
        pairs = bits & (bits >> shift)  # cells whose neighbour is also set
        if pairs & (pairs >> 2 * shift):  # two such pairs back to back = four in a row
            return True
    return False


def _winning_cells(bits: int, empty: int) -> int:
    """The cells of `empty` that would complete a line of four for the bitboard `bits`.

    A cell wins if, along some direction, it has three of the player's chips on one
    side, or two on one side and one on the other. (Written out with _SHIFTS as numbers,
    for speed: up a column 1, along a row 7, diagonals 6 and 8.)
    """
    # Up a column: three chips straight below.
    cells = (bits << 1) & (bits << 2) & (bits << 3)
    # Along a row.
    low, high = bits << 7, bits >> 7  # cells whose neighbour on the low / high side is set
    low2, high2 = low & (bits << 14), high & (bits >> 14)  # two set on that side
    cells |= low2 & ((bits << 21) | high) | high2 & ((bits >> 21) | low)
    # One diagonal.
    low, high = bits << 6, bits >> 6
    low2, high2 = low & (bits << 12), high & (bits >> 12)
    cells |= low2 & ((bits << 18) | high) | high2 & ((bits >> 18) | low)
    # The other diagonal.
    low, high = bits << 8, bits >> 8
    low2, high2 = low & (bits << 16), high & (bits >> 16)
    cells |= low2 & ((bits << 24) | high) | high2 & ((bits >> 24) | low)
    return cells & empty


class MoveResult(Enum):
    MOVE_MADE = 1
    PLAYER1_WON = 2
    PLAYER2_WON = 3
    INVALID_MOVE = 4
    DRAW = 5


# Looked up once: reading an Enum member through its class costs more than a global.
_MOVE_MADE = MoveResult.MOVE_MADE
_INVALID_MOVE = MoveResult.INVALID_MOVE
_DRAW = MoveResult.DRAW
_WON = (_MOVE_MADE, MoveResult.PLAYER1_WON, MoveResult.PLAYER2_WON)  # by winner
_NO_VIEW = np.zeros(0, np.float32)  # fills index 0 of Game._views, so players index it directly
_EMPTY_BOARD = np.zeros((ROWS, COLUMNS), dtype=np.int8)
_EMPTY_VIEW = np.zeros(ROWS * COLUMNS, dtype=np.float32)
_NO_HEIGHTS = [0] * COLUMNS
_ALL_COLUMNS = list(range(COLUMNS))


class Game:
    """A game of Connect 4. Player 1 moves first; row 0 is the top of the board.

    `current_player`, `num_moves`, `column_heights`, `result`, `last_move` and
    `winning_cells` are kept up to date by play(); treat them as read-only.
    """

    def __init__(self) -> None:
        # (Copying empty templates is quicker than building from scratch.)
        self.board = _EMPTY_BOARD.copy()
        self._cells = self.board.ravel()  # the same memory, indexed row * COLUMNS + column
        self.column_heights = _NO_HEIGHTS.copy()
        self.current_player = PLAYER1
        self.num_moves = 0
        self.result: MoveResult | None = None  # set once the game has ended
        self.winning_cells: list[tuple[int, int]] = []
        self.last_move: tuple[int, int] | None = None
        self._bits = [0, 0, 0]  # bitboard per player, indexed by PLAYER1 / PLAYER2
        self._valid_moves = _ALL_COLUMNS.copy()  # columns that aren't full, in order
        # The board from each player's side (see perspective), updated move by move.
        self._views = [_NO_VIEW, _EMPTY_VIEW.copy(), _EMPTY_VIEW.copy()]

    @property
    def player1_moves(self) -> int:
        return (self.num_moves + 1) // 2

    @property
    def player2_moves(self) -> int:
        return self.num_moves // 2

    @property
    def is_over(self) -> bool:
        return self.result is not None

    def is_valid_move(self, column: int) -> bool:
        return 0 <= column < COLUMNS and self.column_heights[column] < ROWS

    def valid_moves(self) -> list[int]:
        return self._valid_moves.copy()

    def _winning_cells_of(self, player: int) -> int:
        """Bitboard of the cells where `player`'s next chip would complete a line of four."""
        bits = self._bits
        # Adding the bottom row to the occupied cells carries into each column's
        # lowest empty cell; a full column carries into its spare bit, which is dropped.
        playable = ((bits[1] | bits[2]) + _BOTTOM_ROW) & _ALL_CELLS
        return _winning_cells(bits[player], playable)

    def would_win(self, column: int, player: int) -> bool:
        """Whether `player` dropping a chip in `column` would complete a line of four."""
        if not 0 <= column < COLUMNS:
            return False
        column_cells = ((1 << ROWS) - 1) << column * _COLUMN_BITS
        return bool(self._winning_cells_of(player) & column_cells)

    def winning_moves(self, player: int) -> list[int]:
        """The columns where `player` dropping a chip would complete a line of four."""
        cells = self._winning_cells_of(player)
        if not cells:
            return []
        column_cells = (1 << ROWS) - 1
        return [column for column in range(COLUMNS) if cells >> column * _COLUMN_BITS & column_cells]

    def first_winning_move(self, player: int) -> int | None:
        """The lowest-numbered column where `player` would complete a line of four, if any.

        The same as winning_moves(player)[0], but quicker.
        """
        cells = self._winning_cells_of(player)
        if not cells:
            return None
        # Bits are numbered column by column, so the lowest set bit is in the lowest column.
        return ((cells & -cells).bit_length() - 1) // _COLUMN_BITS

    def perspective(self, player: int) -> np.ndarray:
        """The board seen by `player`: 42 float32s, row by row from the top, +1 for
        `player`'s chips, -1 for the opponent's, 0 for empty. A new array each call.
        """
        return self._views[player].copy()

    def vectorize_board(self) -> np.ndarray:
        """The board as 42 floats, row by row from the top: 0 empty, 1 player 1, 2 player 2."""
        return self.board.astype(np.float32).ravel()

    def play(self, column: int) -> MoveResult:
        """Drop the current player's chip into `column` (0-6).

        A full column returns INVALID_MOVE and leaves the turn unchanged.
        """
        if self.result is not None:
            raise RuntimeError("The game is already over")
        if not 0 <= column < COLUMNS:
            raise ValueError(f"Column must be between 0 and {COLUMNS - 1}, got {column}")
        heights = self.column_heights
        height = heights[column]
        if height == ROWS:
            return _INVALID_MOVE

        player = self.current_player
        heights[column] = height + 1
        if height == ROWS - 1:
            self._valid_moves.remove(column)
        row = ROWS - 1 - height
        cell = row * COLUMNS + column
        self._cells[cell] = player
        views = self._views
        views[player][cell] = 1.0
        views[PLAYER1 + PLAYER2 - player][cell] = -1.0
        bit = column * _COLUMN_BITS + height
        bits = self._bits[player] | 1 << bit
        self._bits[player] = bits
        self.current_player = PLAYER1 + PLAYER2 - player
        moves = self.num_moves + 1
        self.num_moves = moves
        self.last_move = (row, column)

        # Four in a row. Only lines through the new chip are possible, so vertically
        # just the chip and the three below it; in the other directions, two
        # neighbouring pairs back to back (_has_four written out, for speed).
        if moves >= 2 * CONNECT - 1 and (
            (height >= CONNECT - 1 and bits >> (bit - CONNECT + 1) & 0b1111 == 0b1111)
            or (pairs := bits & bits >> 7) & pairs >> 14
            or (pairs := bits & bits >> 6) & pairs >> 12
            or (pairs := bits & bits >> 8) & pairs >> 16
        ):
            self.winning_cells = self._winning_line(bit, bits)
            self.result = _WON[player]
            return self.result
        if moves == ROWS * COLUMNS:
            self.result = _DRAW
            return _DRAW
        return _MOVE_MADE

    def player1_move(self, column: int) -> MoveResult:
        return self._play_as(PLAYER1, column)

    def player2_move(self, column: int) -> MoveResult:
        return self._play_as(PLAYER2, column)

    def _play_as(self, player: int, column: int) -> MoveResult:
        if self.current_player != player:
            raise RuntimeError(f"It's player {self.current_player}'s turn")
        return self.play(column)

    @staticmethod
    def _winning_line(bit: int, bits: int) -> list[tuple[int, int]]:
        """The cells (row, column) of a line of 4+ through cell `bit` of bitboard `bits`,
        or [] if there isn't one. The cell comes first, then its neighbours one way, then the other.
        """
        for step in _LINE_STEPS:
            line = [bit]
            for direction in (step, -step):
                other = bit + direction
                while other >= 0 and bits >> other & 1:  # spare bits are never set
                    line.append(other)
                    other += direction
            if len(line) >= CONNECT:
                return [(ROWS - 1 - b % _COLUMN_BITS, b // _COLUMN_BITS) for b in line]
        return []


if __name__ == "__main__":
    from play import main

    main()
