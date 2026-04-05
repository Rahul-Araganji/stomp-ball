import pygame
import sys
import random
import math
import numpy as np

# --- Constants ---
WIDTH, HEIGHT = 900, 600
FPS = 60

# Colors
BG_COLOR     = (15, 15, 25)
WALL_COLOR   = (50, 55, 80)
PLAYER_COLOR = (80, 180, 255)
ENEMY_COLOR  = (255, 80, 100)
TEXT_COLOR   = (220, 220, 220)
WIN_COLOR    = (80, 255, 150)
LOSE_COLOR   = (255, 80, 80)
KILL_COLOR   = (255, 220, 50)

# Arena boundaries
BOX_LEFT   = 60
BOX_RIGHT  = WIDTH - 60
BOX_BOTTOM = HEIGHT - 80
BOX_TOP    = 80

# Physics
GRAVITY    = 0.55
JUMP_FORCE = -15.0
ACCEL      = 1.2
FRICTION   = 0.80
AIR_DRAG   = 0.97
MAX_SPEED  = 7.0
BALL_RADIUS = 22

KILL_HALF_ANGLE = math.radians(45)

# RL Parameters
LEARNING_RATE = 0.1
DISCOUNT      = 0.95
EPSILON       = 1.0
EPSILON_MIN   = 0.05
EPSILON_DECAY = 0.995

# State space bins
X_BINS  = 8
Y_BINS  = 4
VX_BINS = 4
VY_BINS = 4
N_ACTIONS = 4  # 0=nothing, 1=left, 2=right, 3=jump

# Q-table: all zeros, agent knows nothing yet
q_table = np.zeros((X_BINS, Y_BINS, VX_BINS, VY_BINS, 2, N_ACTIONS))


def get_state(enemy, player):
    arena_w = BOX_RIGHT - BOX_LEFT
    arena_h = BOX_BOTTOM - BOX_TOP

    rel_x   = (player.x - enemy.x) / arena_w
    rel_y   = (player.y - enemy.y) / arena_h
    vx_norm = max(-1, min(1, enemy.vx / MAX_SPEED))
    vy_norm = max(-1, min(1, enemy.vy / 15.0))

    def bucketize(val, n_bins, low=-1, high=1):
        val = max(low, min(high, val))
        idx = int((val - low) / (high - low) * n_bins)
        return min(idx, n_bins - 1)

    bx  = bucketize(rel_x, X_BINS)
    by  = bucketize(rel_y, Y_BINS)
    bvx = bucketize(vx_norm, VX_BINS)
    bvy = bucketize(vy_norm, VY_BINS)
    on_ground = int(enemy.on_ground)

    return (bx, by, bvx, bvy, on_ground)


def choose_action(state, epsilon):
    if random.random() < epsilon:
        return random.randint(0, N_ACTIONS - 1)
    else:
        return int(np.argmax(q_table[state]))


def update_q(state, action, reward, next_state):
    old_q       = q_table[state][action]
    future_best = np.max(q_table[next_state])
    new_q       = old_q + LEARNING_RATE * (reward + DISCOUNT * future_best - old_q)
    q_table[state][action] = new_q


def get_reward(result, enemy, player, prev_dist):
    if result == "enemy_wins":
        return 1.0
    if result == "player_wins":
        return -1.0
    curr_dist = math.sqrt((enemy.x - player.x)**2 + (enemy.y - player.y)**2)
    return 0.01 if curr_dist < prev_dist else -0.01


def apply_action(enemy, action):
    if action == 1:
        enemy.vx -= ACCEL
    elif action == 2:
        enemy.vx += ACCEL
    elif action == 3:
        if enemy.on_ground:
            enemy.vy = JUMP_FORCE
    enemy.vx = max(-MAX_SPEED, min(MAX_SPEED, enemy.vx))


class Ball:
    def __init__(self, x, y, color, radius=BALL_RADIUS):
        self.x   = float(x)
        self.y   = float(y)
        self.vx  = 0.0
        self.vy  = 0.0
        self.radius = radius
        self.color  = color
        self.on_ground = False

    def apply_gravity(self):
        self.vy += GRAVITY

    def apply_friction(self):
        if self.on_ground:
            self.vx *= FRICTION
        else:
            self.vx *= AIR_DRAG

    def clamp_to_box(self):
        if self.y + self.radius >= BOX_BOTTOM:
            self.y = BOX_BOTTOM - self.radius
            self.vy = 0.0
            self.on_ground = True
        else:
            self.on_ground = False
        if self.y - self.radius <= BOX_TOP:
            self.y = BOX_TOP + self.radius
            self.vy = abs(self.vy) * 0.2
        if self.x - self.radius <= BOX_LEFT:
            self.x = BOX_LEFT + self.radius
            self.vx = abs(self.vx) * 0.3
        if self.x + self.radius >= BOX_RIGHT:
            self.x = BOX_RIGHT - self.radius
            self.vx = -abs(self.vx) * 0.3

    def move(self):
        self.x += self.vx
        self.y += self.vy

    def draw(self, screen):
        ix, iy = int(self.x), int(self.y)
        shadow_r = max(4, int(self.radius * 0.55))
        shadow_surf = pygame.Surface((shadow_r * 2, shadow_r // 2 + 2), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow_surf, (0, 0, 0, 55), shadow_surf.get_rect())
        screen.blit(shadow_surf, (ix - shadow_r, BOX_BOTTOM - 5))
        pygame.draw.circle(screen, self.color, (ix, iy), self.radius)
        self._draw_kill_arc(screen, ix, iy)
        pygame.draw.circle(screen, (255, 255, 255),
                           (ix - self.radius // 3, iy - self.radius // 3),
                           self.radius // 5)

    def _draw_kill_arc(self, screen, ix, iy):
        points = [(ix, iy)]
        steps = 20
        start_angle = math.pi * 1.5 - KILL_HALF_ANGLE
        end_angle   = math.pi * 1.5 + KILL_HALF_ANGLE
        for i in range(steps + 1):
            angle = start_angle + (end_angle - start_angle) * i / steps
            px = ix + math.cos(angle) * self.radius
            py = iy + math.sin(angle) * self.radius
            points.append((px, py))
        pygame.draw.polygon(screen, KILL_COLOR, points)
        arc_points = points[1:]
        if len(arc_points) >= 2:
            pygame.draw.lines(screen, (200, 160, 0), False, arc_points, 2)


class RLEnemy(Ball):
    def __init__(self, x, y):
        super().__init__(x, y, ENEMY_COLOR)

    def update(self, action):
        apply_action(self, action)
        self.apply_gravity()
        self.apply_friction()
        self.move()
        self.clamp_to_box()
        if self.x - self.radius <= BOX_LEFT:
            self.x = BOX_LEFT + self.radius
            self.vx = abs(self.vx)
        if self.x + self.radius >= BOX_RIGHT:
            self.x = BOX_RIGHT - self.radius
            self.vx = -abs(self.vx)


def resolve_ball_collision(a, b):
    dx = b.x - a.x
    dy = b.y - a.y
    dist = math.sqrt(dx * dx + dy * dy)
    min_dist = a.radius + b.radius
    if dist == 0 or dist >= min_dist:
        return
    nx = dx / dist
    ny = dy / dist
    overlap = min_dist - dist
    a.x -= nx * overlap * 0.5
    a.y -= ny * overlap * 0.5
    b.x += nx * overlap * 0.5
    b.y += ny * overlap * 0.5
    dvx = a.vx - b.vx
    dvy = a.vy - b.vy
    dot = dvx * nx + dvy * ny
    if dot <= 0:
        return
    restitution = 0.6
    impulse = (1 + restitution) * dot * 0.5
    a.vx -= impulse * nx
    a.vy -= impulse * ny
    b.vx += impulse * nx
    b.vy += impulse * ny


def circle_touches_kill_zone(ball, other):
    def in_zone(px, py):
        dx = px - ball.x
        dy = py - ball.y
        dist = math.sqrt(dx * dx + dy * dy)
        if dist > ball.radius:
            return False
        if dist == 0:
            return True
        angle = math.atan2(dy, dx)
        up = -math.pi / 2
        diff = abs(((angle - up) + math.pi) % (2 * math.pi) - math.pi)
        return diff <= KILL_HALF_ANGLE
    if in_zone(other.x, other.y):
        return True
    for i in range(36):
        a = 2 * math.pi * i / 36
        px = other.x + math.cos(a) * other.radius
        py = other.y + math.sin(a) * other.radius
        if in_zone(px, py):
            return True
    return False


def check_stomp(player, enemy):
    dx = player.x - enemy.x
    dy = player.y - enemy.y
    dist = math.sqrt(dx * dx + dy * dy)
    if dist >= player.radius + enemy.radius:
        return None
    if circle_touches_kill_zone(enemy, player):
        return "player_wins"
    if circle_touches_kill_zone(player, enemy):
        return "enemy_wins"
    return None


def draw_arena(screen):
    screen.fill(BG_COLOR)
    arena_rect = pygame.Rect(BOX_LEFT, BOX_TOP, BOX_RIGHT - BOX_LEFT, BOX_BOTTOM - BOX_TOP)
    pygame.draw.rect(screen, (25, 28, 45), arena_rect)
    pygame.draw.rect(screen, WALL_COLOR, arena_rect, 4, border_radius=8)


def draw_hud(screen, font, result, episode, epsilon, wins, losses):
    controls = font.render("← → to move   |   SPACE to jump   |   R to next round", True, (100, 105, 130))
    screen.blit(controls, (WIDTH // 2 - controls.get_width() // 2, 28))

    stats = font.render(
        f"Episode: {episode}   ε (randomness): {epsilon:.3f}   Agent W: {wins}  L: {losses}",
        True, (120, 180, 120)
    )
    screen.blit(stats, (BOX_LEFT, BOX_BOTTOM + 10))

    if result is not None:
        msg   = "YOU WIN!" if result == "player_wins" else "YOU LOSE!"
        color = WIN_COLOR  if result == "player_wins" else LOSE_COLOR
        big   = pygame.font.SysFont("Arial", 52, bold=True)
        small = pygame.font.SysFont("Arial", 22)
        t = big.render(msg, True, color)
        s = small.render("Press R for next round", True, TEXT_COLOR)
        screen.blit(t, (WIDTH // 2 - t.get_width() // 2, HEIGHT // 2 - 40))
        screen.blit(s, (WIDTH // 2 - s.get_width() // 2, HEIGHT // 2 + 30))


def reset():
    player = Ball(WIDTH // 3, BOX_BOTTOM - BALL_RADIUS - 1, PLAYER_COLOR)
    enemy  = RLEnemy(2 * WIDTH // 3, BOX_BOTTOM - BALL_RADIUS - 1)
    return player, enemy


def main():
    global EPSILON

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Stomp Ball — RL Agent")
    clock  = pygame.time.Clock()
    font   = pygame.font.SysFont("Arial", 18)

    player, enemy = reset()
    result   = None
    episode  = 1
    agent_wins   = 0
    agent_losses = 0

    state     = get_state(enemy, player)
    action    = choose_action(state, EPSILON)
    prev_dist = math.sqrt((enemy.x - player.x)**2 + (enemy.y - player.y)**2)

    while True:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r and result is not None:
                    # End of episode: decay epsilon, reset game
                    EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)
                    episode += 1
                    player, enemy = reset()
                    result    = None
                    state     = get_state(enemy, player)
                    action    = choose_action(state, EPSILON)
                    prev_dist = math.sqrt((enemy.x - player.x)**2 + (enemy.y - player.y)**2)
                if event.key == pygame.K_SPACE and result is None:
                    if player.on_ground:
                        player.vy = JUMP_FORCE

        if result is None:
            # Player input
            keys = pygame.key.get_pressed()
            if keys[pygame.K_LEFT]:
                player.vx -= ACCEL
            elif keys[pygame.K_RIGHT]:
                player.vx += ACCEL
            player.vx = max(-MAX_SPEED, min(MAX_SPEED, player.vx))
            player.apply_gravity()
            player.apply_friction()
            player.move()
            player.clamp_to_box()

            # Agent acts
            enemy.update(action)

            # Check result
            result = check_stomp(player, enemy)
            resolve_ball_collision(player, enemy)

            # Q-learning update
            next_state = get_state(enemy, player)
            reward     = get_reward(result, enemy, player, prev_dist)
            update_q(state, action, reward, next_state)

            state     = next_state
            action    = choose_action(state, EPSILON)
            prev_dist = math.sqrt((enemy.x - player.x)**2 + (enemy.y - player.y)**2)

            if result == "enemy_wins":
                agent_wins += 1
            elif result == "player_wins":
                agent_losses += 1

        draw_arena(screen)
        enemy.draw(screen)
        player.draw(screen)
        draw_hud(screen, font, result, episode, EPSILON, agent_wins, agent_losses)

        p_label = font.render("YOU", True, PLAYER_COLOR)
        e_label = font.render("RL", True, ENEMY_COLOR)
        screen.blit(p_label, (int(player.x) - p_label.get_width() // 2, int(player.y) - player.radius - 22))
        screen.blit(e_label, (int(enemy.x) - e_label.get_width() // 2, int(enemy.y) - enemy.radius - 22))

        pygame.display.flip()


if __name__ == "__main__":
    main()