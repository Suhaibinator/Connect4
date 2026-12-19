"""Play Connect 4 in a pygame window, against a friend or a trained network.

    uv run play.py                 two players on one computer
    uv run play.py --ai            you (yellow, first) against the best network in population.pkl
    uv run play.py --ai-first      the network plays yellow and moves first

Controls:
    Mouse          hover a column and click to drop a chip
    1-7            drop a chip in that column
    Left / Right   move the chip, Space / Enter / Down to drop it
    R              new game (also click or Space once a game is over)
    Esc / Q        quit
"""

import argparse
import math
from collections.abc import Callable
from dataclasses import dataclass

import pygame
import pygame.gfxdraw

from game import COLUMNS, EMPTY, PLAYER1, PLAYER2, ROWS, Game, MoveResult

# Layout, in pixels
CELL = 90
HOLE_RADIUS = 36
PIECE_RADIUS = 35
MARGIN = 30  # window edge to the first column
PAD = 12  # board edge to the first hole
CORNER = 22
SHADOW = 8
HEADER = 110
WIDTH = COLUMNS * CELL + 2 * MARGIN
HEIGHT = HEADER + ROWS * CELL + 80
FOOTER_Y = HEIGHT - 34

# Colors
BACKGROUND = (15, 20, 38)
SLOT = (9, 12, 24)
BOARD = (37, 99, 235)
BOARD_RIM = (29, 78, 196)
BOARD_SHADOW = (16, 42, 120)
TEXT = (226, 232, 240)
MUTED = (122, 134, 160)
WHITE = (255, 255, 255)
PIECE_COLORS = {  # face, rim
    PLAYER1: ((250, 204, 21), (202, 138, 4)),
    PLAYER2: ((239, 68, 68), (185, 28, 28)),
}
PLAYER_NAMES = {PLAYER1: "Yellow", PLAYER2: "Red"}

# Motion
FPS = 60
GRAVITY = 6000  # px/s²
BOUNCE = 0.25
MIN_BOUNCE_SPEED = 600  # px/s
FLASH_SECONDS = 1.2
AI_DELAY = 0.6  # seconds the AI "thinks" (its chip moves to its column first)

FONTS = "avenirnext,helveticaneue,helvetica,arial"


def cell_center(row: int, column: int) -> tuple[int, int]:
    return MARGIN + column * CELL + CELL // 2, HEADER + row * CELL + CELL // 2


def column_at(x: int) -> int | None:
    column = (x - MARGIN) // CELL
    return column if 0 <= column < COLUMNS else None


def mix(a: tuple[int, ...], b: tuple[int, ...], t: float) -> tuple[int, ...]:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def draw_circle(surface: pygame.Surface, x: float, y: float, radius: int, color) -> None:
    x, y = round(x), round(y)
    pygame.gfxdraw.filled_circle(surface, x, y, radius, color)
    pygame.gfxdraw.aacircle(surface, x, y, radius, color)


def draw_piece(surface, x: float, y: float, player: int, radius=PIECE_RADIUS, dim=0.0) -> None:
    face, rim = (mix(c, BACKGROUND, dim) for c in PIECE_COLORS[player])
    draw_circle(surface, x, y, radius, rim)
    draw_circle(surface, x, y, radius - max(2, radius // 6), face)


def build_board_surface() -> pygame.Surface:
    """The blue board with see-through holes, drawn at 4x and scaled down for smooth edges."""
    s = 4
    w, h = COLUMNS * CELL + 2 * PAD, ROWS * CELL + 2 * PAD
    big = pygame.Surface((w * s, (h + SHADOW) * s), pygame.SRCALPHA)
    pygame.draw.rect(big, BOARD_SHADOW, (0, SHADOW * s, w * s, h * s), border_radius=CORNER * s)
    pygame.draw.rect(big, BOARD, (0, 0, w * s, h * s), border_radius=CORNER * s)
    for row in range(ROWS):
        for column in range(COLUMNS):
            center = ((PAD + column * CELL + CELL // 2) * s, (PAD + row * CELL + CELL // 2) * s)
            pygame.draw.circle(big, BOARD_RIM, center, (HOLE_RADIUS + 4) * s)
            pygame.draw.circle(big, (0, 0, 0, 0), center, HOLE_RADIUS * s)
    return pygame.transform.smoothscale(big, (w, h + SHADOW)).convert_alpha()


AI = Callable[[Game], int]  # picks a column for the player to move


def load_ai(population_path: str) -> AI:
    """The best network from a training run, as a player that only picks columns with room."""
    import main as training  # imports PyTorch and DEAP, so only when an AI is wanted

    params = training.load_best(population_path)

    def choose(game: Game) -> int:
        scores = training.column_scores(params, game.vectorize_board())
        return max(game.valid_moves(), key=lambda column: scores[column])

    return choose


@dataclass
class FallingPiece:
    player: int
    row: int
    column: int
    y: float
    velocity: float = 0.0


class App:
    def __init__(self, ai: AI | None = None, ai_player: int = PLAYER2) -> None:
        self.ai = ai
        self.ai_player = ai_player
        if ai:
            human = PLAYER1 if ai_player == PLAYER2 else PLAYER2
            self.names = {human: "You", ai_player: "AI"}
        else:
            self.names = dict(PLAYER_NAMES)
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Connect 4")
        self.clock = pygame.time.Clock()
        self.board_surface = build_board_surface()
        self.column_glow = pygame.Surface((CELL, ROWS * CELL + 2 * PAD), pygame.SRCALPHA)
        self.column_glow.fill((255, 255, 255, 20))
        self.title_font = pygame.font.SysFont(FONTS, 44, bold=True)
        self.font = pygame.font.SysFont(FONTS, 24, bold=True)
        self.scores = {PLAYER1: 0, PLAYER2: 0}
        self.hover_column = COLUMNS // 2
        self.preview_x = float(cell_center(0, self.hover_column)[0])
        self.time = 0.0
        self.new_game()

    def new_game(self) -> None:
        self.game = Game()
        self.falling: FallingPiece | None = None
        self.flash_text = ""
        self.flash_until = 0.0
        self.ai_column: int | None = None
        self.ai_moves_at = 0.0

    @property
    def accepting_moves(self) -> bool:
        return not self.game.is_over and self.falling is None

    @property
    def ai_turn(self) -> bool:
        return self.ai is not None and self.game.current_player == self.ai_player

    @property
    def showing_result(self) -> bool:
        return self.game.is_over and self.falling is None

    # ---- input -------------------------------------------------------------

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handle one event; return False to quit."""
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.MOUSEMOTION:
            column = column_at(event.pos[0])
            if column is not None and not self.ai_turn:
                self.hover_column = column
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            column = column_at(event.pos[0])
            if self.showing_result:
                self.new_game()
            elif column is not None:
                self.drop(column)
        elif event.type == pygame.KEYDOWN:
            key = event.key
            if key in (pygame.K_ESCAPE, pygame.K_q):
                return False
            if key == pygame.K_r:
                self.new_game()
            elif self.ai_turn and not self.game.is_over:
                pass  # the AI is choosing; ignore moves until it's done
            elif key in (pygame.K_LEFT, pygame.K_a):
                self.hover_column = max(0, self.hover_column - 1)
            elif key in (pygame.K_RIGHT, pygame.K_d):
                self.hover_column = min(COLUMNS - 1, self.hover_column + 1)
            elif key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_DOWN, pygame.K_s):
                if self.showing_result:
                    self.new_game()
                else:
                    self.drop(self.hover_column)
            elif pygame.K_1 <= key < pygame.K_1 + COLUMNS:
                self.hover_column = key - pygame.K_1
                self.drop(self.hover_column)
        return True

    def drop(self, column: int, by_ai: bool = False) -> None:
        if not self.accepting_moves or (self.ai_turn and not by_ai):
            return
        player = self.game.current_player
        if self.game.play(column) == MoveResult.INVALID_MOVE:
            self.flash("That column is full")
            return
        assert self.game.last_move is not None  # set by the move just played
        row, _ = self.game.last_move
        self.falling = FallingPiece(player, row, column, y=HEADER / 2)

    def flash(self, text: str) -> None:
        self.flash_text = text
        self.flash_until = self.time + FLASH_SECONDS

    # ---- animation ---------------------------------------------------------

    def update(self, dt: float) -> None:
        self.time += dt
        target_x = cell_center(0, self.hover_column)[0]
        self.preview_x += (target_x - self.preview_x) * min(1.0, dt * 18)

        if self.ai is not None and self.accepting_moves and self.ai_turn:
            if self.ai_column is None:
                self.ai_column = self.ai(self.game)
                self.ai_moves_at = self.time + AI_DELAY
                self.hover_column = self.ai_column
            elif self.time >= self.ai_moves_at:
                column, self.ai_column = self.ai_column, None
                self.drop(column, by_ai=True)

        piece = self.falling
        if piece is None:
            return
        piece.velocity += GRAVITY * dt
        piece.y += piece.velocity * dt
        target_y = cell_center(piece.row, piece.column)[1]
        if piece.y >= target_y:
            piece.y = target_y
            if piece.velocity > MIN_BOUNCE_SPEED:
                piece.velocity *= -BOUNCE
            else:
                self.falling = None
                self.on_landed()

    def on_landed(self) -> None:
        if self.game.result == MoveResult.PLAYER1_WON:
            self.scores[PLAYER1] += 1
        elif self.game.result == MoveResult.PLAYER2_WON:
            self.scores[PLAYER2] += 1

    # ---- drawing -----------------------------------------------------------

    def draw(self) -> None:
        screen = self.screen
        screen.fill(BACKGROUND)

        # Pieces sit behind the board, so they show through the holes.
        for row in range(ROWS):
            for column in range(COLUMNS):
                x, y = cell_center(row, column)
                player = self.game.board[row, column]
                is_falling = self.falling and (row, column) == (self.falling.row, self.falling.column)
                if player == EMPTY or is_falling:
                    draw_circle(screen, x, y, HOLE_RADIUS, SLOT)
                else:
                    draw_piece(screen, x, y, player)
        if self.falling:
            x, _ = cell_center(0, self.falling.column)
            draw_piece(screen, x, self.falling.y, self.falling.player)

        if self.accepting_moves and self.game.is_valid_move(self.hover_column):
            screen.blit(self.column_glow, (MARGIN + self.hover_column * CELL, HEADER - PAD))
        screen.blit(self.board_surface, (MARGIN - PAD, HEADER - PAD))

        if self.showing_result:
            self.draw_winning_line()
        self.draw_header()
        self.draw_footer()

    def draw_winning_line(self) -> None:
        pulse = 0.5 + 0.5 * math.sin(self.time * 6)
        for row, column in self.game.winning_cells:
            x, y = cell_center(row, column)
            face, _ = PIECE_COLORS[self.game.board[row, column]]
            ring = mix(face, WHITE, 0.4 + 0.6 * pulse)
            for r in range(HOLE_RADIUS - 14, HOLE_RADIUS - 9):
                pygame.gfxdraw.aacircle(self.screen, x, y, r, ring)

    def draw_header(self) -> None:
        if self.accepting_moves:
            full = not self.game.is_valid_move(self.hover_column)
            draw_piece(self.screen, self.preview_x, HEADER / 2, self.game.current_player, dim=0.7 if full else 0.0)
        elif self.showing_result:
            if self.game.result == MoveResult.DRAW:
                text, color = "It's a draw!", TEXT
            else:
                winner = PLAYER1 if self.game.result == MoveResult.PLAYER1_WON else PLAYER2
                name = self.names[winner]
                text = "You win!" if name == "You" else f"{name} wins!"
                color = PIECE_COLORS[winner][0]
            self.blit_text(self.title_font, text, color, center=(WIDTH // 2, HEADER // 2))

    def draw_footer(self) -> None:
        for player, side in ((PLAYER1, -1), (PLAYER2, 1)):
            icon_x = WIDTH // 2 + side * (WIDTH // 2 - MARGIN - 10)
            draw_piece(self.screen, icon_x, FOOTER_Y, player, radius=10)
            label = f"{self.names[player]}  {self.scores[player]}"
            anchor = "midleft" if side < 0 else "midright"
            self.blit_text(self.font, label, TEXT, **{anchor: (icon_x - side * 20, FOOTER_Y)})

        if self.time < self.flash_until:
            text, color = self.flash_text, MUTED
        elif not self.game.is_over:
            player = self.game.current_player
            name = self.names[player]
            text = "Your turn" if name == "You" else f"{name}'s turn"
            color = PIECE_COLORS[player][0]
        elif self.showing_result:
            text, color = "Click to play again", MUTED
        else:
            return
        self.blit_text(self.font, text, color, center=(WIDTH // 2, FOOTER_Y))

    def blit_text(self, font: pygame.font.Font, text: str, color, **anchor) -> None:
        surface = font.render(text, True, color)
        self.screen.blit(surface, surface.get_rect(**anchor))

    # ---- main loop ---------------------------------------------------------

    def run(self) -> None:
        while True:
            dt = min(self.clock.tick(FPS) / 1000, 1 / 30)
            for event in pygame.event.get():
                if not self.handle_event(event):
                    return
            self.update(dt)
            self.draw()
            pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Connect 4.")
    parser.add_argument("--ai", action="store_true", help="play against the best network from a training run")
    parser.add_argument("--ai-first", action="store_true", help="the AI plays yellow and moves first (implies --ai)")
    parser.add_argument(
        "--population",
        default="population.pkl",
        help="population saved by main.py (default: %(default)s)",
    )
    args = parser.parse_args()

    ai = None
    if args.ai or args.ai_first:
        try:
            ai = load_ai(args.population)
        except FileNotFoundError:
            parser.error(f"{args.population} not found; train first with `uv run main.py`")

    try:
        App(ai, ai_player=PLAYER1 if args.ai_first else PLAYER2).run()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
