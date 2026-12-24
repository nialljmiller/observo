<?php
// Newest-first page of camera image names for image_viewer.html. Directory
// listing is disabled in Apache. Only camera file names are returned.
const PER_PAGE = 12;

$page = filter_input(INPUT_GET, 'page', FILTER_VALIDATE_INT, ['options' => ['min_range' => 1, 'max_range' => 1000000]]) ?: 1;
$names = @scandir(__DIR__ . '/images', SCANDIR_SORT_DESCENDING);

header('Content-Type: application/json');
header('Cache-Control: no-store');
if ($names === false) {
    http_response_code(503);
    echo json_encode(['total' => 0, 'images' => []]);
    exit;
}
$names = preg_grep('/^\d{8}_\d{6}\.jpg$/D', $names);
$images = array_values(array_slice($names, ($page - 1) * PER_PAGE, PER_PAGE));
echo json_encode([
    'total' => count($names),
    'images' => $images,
    // The images that have a small copy in previews/ (the newest ones).
    'previews' => array_values(array_filter($images, fn($name) => is_file(__DIR__ . '/previews/' . $name))),
]);
