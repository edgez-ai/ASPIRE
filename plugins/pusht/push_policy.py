for index in range(STEP_BUDGET):
    frame = get_observation()
    target = choose_target(frame)
    if step(target):
        break
result = index + 1
