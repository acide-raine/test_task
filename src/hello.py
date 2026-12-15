GREEN = "\033[32m"
RESET = "\033[0m"


def draw_a(height: int = 10, fill: str = "█", leg: int = 4, bar_rows: int = 2) -> list[str]:
    '''

    Буква А из символов.
    Две ноги расходятся от вершины вниз, на 2/3 высоты стоит перекладина.
    Каждая строка сдвигается на 2 символа, чтобы буква не выглядела узкой
    (символ в терминале примерно вдвое выше, чем шире).

    :param height: int – высота буквы в строках
           fill: str – символ заливки
           leg: int – толщина ноги в символах
           bar_rows: int – толщина перекладины в строках

    :return: список строк, из которых состоит буква
    '''
    width = 4 * height + leg
    center = width // 2
    bar_start = int(height * 0.62)
    lines = []

    for i in range(height):
        row = [" "] * width
        left = center - leg // 2 - 2 * i
        right = center + leg // 2 + 2 * i

        if bar_start <= i < bar_start + bar_rows:
            row[left:right] = fill * (right - left)

        else:
            row[left:left + leg] = fill * leg
            row[right - leg:right] = fill * leg
        lines.append("".join(row).rstrip())

    return lines


def main() -> None:
    '''

    Печатает букву А и приветствие.

    :return: None, результат выводится через print
    '''
    logo = draw_a()
    width = max(len(line) for line in logo)

    for line in logo:
        print(GREEN + line + RESET)

    print()
    print("Hello, АГРОЭКО!".center(width))


if __name__ == "__main__":
    main()